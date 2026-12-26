#include "twin/actuator.hpp"

#include <cstdint>
#include <cstring>

namespace twin {
namespace {

// tanh for a whole layer, exact to about 1e-15. The compiler can vectorise it, which it cannot do with
// std::tanh; the networks spend most of their time here.
void bend(double* x, int n) {
  constexpr double kLn2High = 6.93147180369123816490e-01, kLn2Low = 1.90821492927058770002e-10;
  constexpr double kRound =
      6755399441055744.0;  // 1.5 * 2^52: adding it leaves the integer in the lowest bits
  for (int i = 0; i < n; ++i) {
    const double low = x[i] > -20 ? x[i] : -20, y = 2 * (low < 20 ? low : 20);
    const double shifted = y * 1.4426950408889634 + kRound, k = shifted - kRound;
    const double r = (y - k * kLn2High) - k * kLn2Low;
    double e = 1.0 / 6227020800;  // Taylor series of exp(r) for |r| < 0.35, written out for the vectoriser
    e = (((e * r + 1.0 / 479001600) * r + 1.0 / 39916800) * r + 1.0 / 3628800) * r + 1.0 / 362880;
    e = (((e * r + 1.0 / 40320) * r + 1.0 / 5040) * r + 1.0 / 720) * r + 1.0 / 120;
    e = ((((e * r + 1.0 / 24) * r + 1.0 / 6) * r + 0.5) * r + 1) * r + 1;
    std::uint64_t bits;
    std::memcpy(&bits, &shifted, sizeof bits);
    bits = (bits + 1023) << 52;
    double power;
    std::memcpy(&power, &bits, sizeof power);
    x[i] = 1 - 2 / (e * power + 1);
  }
}

}  // namespace

Mlp::Mlp(const double* weights, int in, int hidden, int out)
    : in_(in), hidden_(hidden), out_(out), w_(weights, weights + size(in, hidden, out)) {}

void Mlp::operator()(const double* x, double* y) const {
  std::array<double, 32> a{}, b{};
  const double* w = w_.data();
  // Every layer is stored as its matrix (inputs in rows) followed by its bias.
  auto layer = [&w](const double* from, int n, double* to, int m, bool last) {
    for (int j = 0; j < m; ++j) to[j] = w[n * m + j];
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < m; ++j) to[j] += from[i] * w[i * m + j];
    if (!last) bend(to, m);
    w += (n + 1) * m;
  };
  layer(x, in_, a.data(), hidden_, false);
  layer(a.data(), hidden_, b.data(), hidden_, false);
  layer(b.data(), hidden_, y, out_, true);
}

ServoModel ServoModel::classical(const double* params) {
  ServoModel m;
  m.motor = MotorParams::from(params);
  return m;
}

ServoModel ServoModel::network(const double* params, const double* weights) {
  ServoModel m = classical(params);
  m.learned = true;
  m.friction = Mlp(weights, 6, kHidden, 4);
  m.torque = Mlp(weights + Mlp::size(6, kHidden, 4), 4 + kMemory, kHidden, 1 + kMemory);
  return m;
}

double Servo::duty(double goal, double q, double w, bool on) const {
  if (!on) return 0;
  const auto& p = model_->motor;
  double error = goal - q;
  error -= std::clamp(error, -kDeadband, kDeadband);
  const double u = error * firmware_.gain * p.error_gain_ratio - firmware_.damping * p.kd_ratio * w;
  return std::clamp(u, -firmware_.max_duty, firmware_.max_duty);
}

double Servo::current(double duty, double w) const {
  const auto& p = model_->motor;
  return (firmware_.volts * duty - p.kt_emf * (1 + p.warm_kt * warmth_) * w) /
         (p.resistance * (1 + p.warm_r * warmth_));
}

double Servo::motor_torque(double duty, double w) const {
  const auto& p = model_->motor;
  return p.kt * (1 + p.warm_kt * warmth_) * current(duty, w);
}

double Servo::friction_limit(double motor, double external, double w, double side) const {
  const auto& p = model_->motor;
  double limit;
  if (model_->learned) {
    const double m = side * motor / 0.3, e = side * external / 0.3, v = side * w / 3;
    const double x[6] = {m, e, v, std::tanh(5 * v), std::tanh(30 * v), warmth_};
    double c[4];
    model_->friction(x, c);
    for (double& v : c) v = std::log1p(std::exp(-std::abs(v))) + std::max(v, 0.0);  // softplus
    limit = 0.02 * c[0] + 0.2 * c[1] * std::abs(motor) + 0.2 * c[2] * std::abs(external) +
            0.02 * c[3] * std::abs(w);
  } else {
    const double still = std::exp(-std::pow(std::abs(w / p.dtheta_stribeck) + 1e-9, p.alpha));
    const double gear = std::abs(external * p.load_external - motor * p.load_motor);
    const double gear_still = std::abs(external * p.load_external_stribeck - motor * p.load_motor_stribeck);
    double quadratic = 0;
    if (sign(external) != sign(motor)) {
      if (std::abs(external) < std::abs(motor)) quadratic = p.load_external_quad * external * external;
      if (std::abs(external) > std::abs(motor)) quadratic = p.load_motor_quad * motor * motor;
    }
    limit = p.friction_base + gear + still * (p.friction_stribeck + gear_still + quadratic) +
            p.friction_viscous * std::abs(w);
  }
  return limit * std::exp(p.warm_friction * warmth_);
}

double Servo::extra_torque(double motor, double external, double w) {
  if (!model_->learned) return 0;
  double x[4 + kMemory] = {motor / 0.3, external / 0.3, w / 3, std::tanh(10 * w)};
  std::copy(memory_.begin(), memory_.end(), x + 4);
  double y[1 + kMemory], z[1 + kMemory];
  model_->torque(x, y);
  for (double& v : x) v = -v;
  model_->torque(x, z);  // the difference makes a mirrored movement give a mirrored torque
  for (int i = 0; i <= kMemory; ++i) y[i] = (y[i] - z[i]) / 2;
  for (int i = 0; i < kMemory; ++i) memory_[i] += 0.1 * (std::tanh(y[1 + i]) - memory_[i]);
  return 0.1 * y[0];
}

}  // namespace twin
