#include "twin/estimator.hpp"

namespace twin {

PayloadEstimator::PayloadEstimator(const ServoModel* model, const Firmware& firmware, double celsius,
                                   double arm_mass, double length, double q0, double w0,
                                   const EstimatorSettings& settings)
    : servo_(model, firmware, celsius), arm_mass_(arm_mass), length_(length), settings_(settings) {
  x_ = {q0, w0, settings.mass0};
  P_[0][0] = settings.angle_noise * settings.angle_noise;
  P_[1][1] = 0.25;
  P_[2][2] = settings.mass_sigma0 * settings.mass_sigma0;
}

void PayloadEstimator::update(double goal, bool on, double measured) {
  // Lower Cholesky factor of the covariance.
  double L[N][N] = {};
  for (int i = 0; i < N; ++i)
    for (int j = 0; j <= i; ++j) {
      double s = P_[i][j];
      for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
      L[i][j] = i == j ? std::sqrt(std::max(s, 1e-14)) : s / L[j][j];
    }
  const double spread = std::sqrt(static_cast<double>(N));
  std::array<std::array<double, N>, 2 * N> points;
  std::array<double, N> mean{};
  for (int k = 0; k < 2 * N; ++k) {
    auto& p = points[k];
    for (int i = 0; i < N; ++i) p[i] = x_[i] + (k < N ? 1 : -1) * spread * L[i][k % N];
    p[2] = std::max(p[2], 0.0);
    BenchState s{p[0], p[1]};
    Servo copy = servo_;  // every point starts from the same memory of the motor
    bench_step(copy, Load::pendulum(p[2], arm_mass_, length_), goal, on, kBenchStep, s);
    p = {s.q, s.w, p[2]};
    for (int i = 0; i < N; ++i) mean[i] += p[i] / (2 * N);
  }
  BenchState centre{x_[0], x_[1]};  // advances the memory once
  bench_step(servo_, Load::pendulum(x_[2], arm_mass_, length_), goal, on, kBenchStep, centre);
  std::array<std::array<double, N>, N> P{};
  for (const auto& p : points)
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) P[i][j] += (p[i] - mean[i]) * (p[j] - mean[j]) / (2 * N);
  auto square = [](double v) { return v * v; };
  P[0][0] += square(settings_.angle_process) * kBenchStep;
  P[1][1] += square(settings_.speed_process) * kBenchStep;
  P[2][2] += square(settings_.mass_process) * kBenchStep;

  const double S = P[0][0] + square(settings_.angle_noise), innovation = measured - mean[0];
  surprise_ += 0.02 * (innovation * innovation / S - surprise_);
  for (int i = 0; i < N; ++i) x_[i] = mean[i] + P[i][0] / S * innovation;
  x_[2] = std::clamp(x_[2], 0.0, 2.0);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) P_[i][j] = P[i][j] - P[i][0] * P[j][0] / S;
}

}  // namespace twin
