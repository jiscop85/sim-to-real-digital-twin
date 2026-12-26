#include "twin/safety.hpp"

#include <algorithm>

namespace twin {

const char* fault_name(Fault f) {
  switch (f) {
    case Fault::kNone:
      return "none";
    case Fault::kTilt:
      return "tilted too far";
    case Fault::kHeat:
      return "motor too hot";
    case Fault::kSilence:
      return "sensor silent";
    case Fault::kBadNumber:
      return "invalid number";
  }
  return "unknown";
}

Goals SafetyFilter::filter(const Goals& wanted, const Sensors& s, double hottest, double silence, double dt) {
  if (!started_) {  // begin where the joints are, so that switching on never makes a jump
    last_ = s.q;
    started_ = true;
  }
  bool valid = std::isfinite(s.roll) && std::isfinite(s.pitch) && std::isfinite(hottest);
  for (int i = 0; i < kJoints; ++i) valid = valid && std::isfinite(wanted[i]) && std::isfinite(s.q[i]);
  if (fault_ == Fault::kNone) {
    if (!valid)
      fault_ = Fault::kBadNumber;
    else if (!(silence <= limits_.max_silence))
      fault_ = Fault::kSilence;
    else if (std::max(std::abs(s.roll), std::abs(s.pitch)) > limits_.max_tilt)
      fault_ = Fault::kTilt;
    else if (hottest > limits_.max_celsius)
      fault_ = Fault::kHeat;
  }
  if (fault_ != Fault::kNone) return last_;  // hold the last goals; the caller switches the motors off
  const double step = limits_.max_rate * dt;
  for (int i = 0; i < kJoints; ++i) {
    const double inside = std::clamp(wanted[i], limits_.low[i % 3], limits_.high[i % 3]);
    last_[i] += std::clamp(inside - last_[i], -step, step);
  }
  return last_;
}

}  // namespace twin
