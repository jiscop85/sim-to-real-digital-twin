// Last stage before any motor. Every command passes through here, in the simulator as well as on a robot.
#pragma once

#include "twin/controller.hpp"

namespace twin {

struct SafetyLimits {
  std::array<double, 3> low{-0.7, -0.4, -2.6}, high{0.7, 1.9, -0.25};  // abduction, hip, knee (rad)
  double max_rate = 12;                                                // rad/s, change of a goal
  double max_tilt = 0.8;                                               // rad, roll or pitch
  double max_celsius = 65;                                             // of any motor
  double max_silence = 0.06;                                           // s without a new sensor reading
};

enum class Fault { kNone, kTilt, kHeat, kSilence, kBadNumber };
const char* fault_name(Fault f);

class SafetyFilter {
 public:
  explicit SafetyFilter(const SafetyLimits& limits = {}) : limits_(limits) {}
  // Returns goals that are safe to send. After a fault the motors have to be switched off; the fault stays
  // until reset() is called on purpose.
  Goals filter(const Goals& wanted, const Sensors& s, double hottest, double silence, double dt);
  Fault fault() const { return fault_; }
  bool motors_on() const { return fault_ == Fault::kNone; }
  void reset() { *this = SafetyFilter(limits_); }

 private:
  SafetyLimits limits_;
  Fault fault_ = Fault::kNone;
  bool started_ = false;
  Goals last_{};
};

}  // namespace twin
