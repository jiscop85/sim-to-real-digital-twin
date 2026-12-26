#include "twin/controller.hpp"

#include <algorithm>

namespace twin {
namespace {

struct Range {
  const char* name;
  double low, high;
};
enum Index {
  kFrequency,
  kDuty,
  kHeight,
  kLift,
  kStrideGain,
  kStrideBias,
  kStance,
  kFrontX,
  kRearX,
  kPitchZ,
  kRollZ,
  kPitchRateX,
  kRollRateY,
  kYaw,
  kYawRate,
  kPitchX,
  kRollY,
  kPress,
  kLevel,
  kLateral,
};
constexpr Range kRange[kPolicy] = {
    {"step frequency (Hz)", 1.4, 3.6},
    {"share of ground contact", 0.45, 0.75},
    {"body height (m)", 0.105, 0.145},
    {"foot lift (m)", 0.012, 0.045},
    {"stride for the commanded speed", 0.6, 2.4},
    {"constant stride (m)", -0.02, 0.02},
    {"stance width (m)", -0.02, 0.02},
    {"front feet forward (m)", -0.03, 0.03},
    {"rear feet forward (m)", -0.03, 0.03},
    {"pitch to leg length (m/rad)", -0.12, 0.12},
    {"roll to leg length (m/rad)", -0.08, 0.08},
    {"pitch rate to foot x (m s/rad)", -0.02, 0.02},
    {"roll rate to foot y (m s/rad)", -0.02, 0.02},
    {"yaw to stride (m/rad)", -0.12, 0.12},
    {"yaw rate to stride (m s/rad)", -0.03, 0.03},
    {"pitch to foot x (m/rad)", -0.1, 0.1},
    {"roll to foot y (m/rad)", -0.1, 0.1},
    {"push into the ground (m)", 0.0, 0.02},
    {"front lower than rear (m)", -0.015, 0.015},
    {"yaw to foot y (m/rad)", -0.05, 0.05},
};

}  // namespace

const char* Trot::name(int i) { return kRange[i].name; }
double Trot::physical(int i, double unit) {
  return kRange[i].low + (kRange[i].high - kRange[i].low) * (std::clamp(unit, -1.0, 1.0) + 1) / 2;
}

Trot::Trot(const double* policy, const Geometry& geometry) : geometry_(geometry) {
  for (int i = 0; i < kPolicy; ++i) p_[i] = physical(i, policy[i]);
}

bool leg_ik(const Geometry& g, bool left, double x, double y, double z, double* q) {
  const double d = left ? g.side : -g.side;
  const double square = y * y + z * z - d * d;
  bool reachable = square > 1e-6;
  const double drop = std::sqrt(std::max(square, 1e-6));
  q[0] = std::atan2(y, -z) - std::atan2(d, drop);
  const double full = g.thigh + g.shank;
  double r = std::hypot(x, drop);
  if (r > 0.999 * full || r < 0.25 * full) reachable = false;
  r = std::clamp(r, 0.25 * full, 0.999 * full);
  const double lean = std::atan2(-x, drop);
  const double bend = std::acos(
      std::clamp((r * r - g.thigh * g.thigh - g.shank * g.shank) / (2 * g.thigh * g.shank), -1.0, 1.0));
  const double open =
      std::acos(std::clamp((g.thigh * g.thigh + r * r - g.shank * g.shank) / (2 * g.thigh * r), -1.0, 1.0));
  q[1] = lean + open;
  q[2] = -bend;
  return reachable;
}

void leg_fk(const Geometry& g, bool left, const double* q, double* xyz) {
  const double d = left ? g.side : -g.side;
  const double x = -g.thigh * std::sin(q[1]) - g.shank * std::sin(q[1] + q[2]);
  const double drop = g.thigh * std::cos(q[1]) + g.shank * std::cos(q[1] + q[2]);
  xyz[0] = x;
  xyz[1] = d * std::cos(q[0]) + drop * std::sin(q[0]);
  xyz[2] = d * std::sin(q[0]) - drop * std::cos(q[0]);
}

Goals Trot::step(const Sensors& s, const Command& c) {
  const double ramp = std::clamp((time_ - 0.4) / 0.8, 0.0, 1.0);  // stand first, then start gently
  const double yaw = std::remainder(s.yaw - c.yaw, 2 * M_PI);
  const double stance_time = p_[kDuty] / p_[kFrequency];
  Goals goals;
  for (int leg = 0; leg < kLegs; ++leg) {
    const bool left = leg % 2 == 0, front = leg < 2;
    const double side = left ? 1 : -1, end = front ? 1 : -1;
    const double phase = std::fmod(phase_ + (leg == 0 || leg == 3 ? 0.0 : 0.5), 1.0);
    // A heading that is too far left needs longer steps on the left side, and the reverse.
    const double stride = ramp * (p_[kStrideGain] * c.speed * stance_time + p_[kStrideBias] +
                                  side * (p_[kYaw] * yaw + p_[kYawRate] * s.gyro[2]));
    double along, lift = 0, press = 0;
    if (phase < p_[kDuty]) {
      const double u = phase / p_[kDuty];
      along = 0.5 - u;
      press = p_[kPress] * std::sin(M_PI * u);
    } else {
      const double u = (phase - p_[kDuty]) / (1 - p_[kDuty]);
      along = -0.5 + u - std::sin(2 * M_PI * u) / (2 * M_PI);
      lift = p_[kLift] * 0.5 * (1 - std::cos(2 * M_PI * u));
    }
    const double x = stride * along + (front ? p_[kFrontX] : p_[kRearX]) + p_[kPitchRateX] * s.gyro[1] +
                     p_[kPitchX] * s.pitch;
    const double y = side * (geometry_.side + p_[kStance]) + p_[kRollRateY] * s.gyro[0] +
                     p_[kRollY] * s.roll + p_[kLateral] * yaw;
    const double z = -p_[kHeight] + ramp * (lift - press) + end * (p_[kPitchZ] * s.pitch - p_[kLevel] / 2) +
                     side * p_[kRollZ] * s.roll;
    leg_ik(geometry_, left, x, y, z, &goals[3 * leg]);
  }
  time_ += kControlStep;
  if (ramp > 0) phase_ = std::fmod(phase_ + p_[kFrequency] * kControlStep, 1.0);
  return goals;
}

}  // namespace twin
