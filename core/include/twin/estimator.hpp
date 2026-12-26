// The live side of the twin: it runs next to the real servo, sees only commands and measured angles, and
// tells what no sensor measures, here the mass of the payload.
#pragma once

#include "twin/bench.hpp"

namespace twin {

struct EstimatorSettings {
  double mass0 = 0.12, mass_sigma0 = 0.10;  // kg, first guess and its standard deviation
  double angle_noise = 0.03;                // rad, sensor and model together
  double speed_process = 1.5;   // rad/s per square root of a second: what the model does not explain
  double mass_process = 0.003;  // kg per square root of a second
  double angle_process = 0.1;   // rad per square root of a second
};

// Unscented Kalman filter over angle, speed and payload mass.
class PayloadEstimator {
 public:
  PayloadEstimator(const ServoModel* model, const Firmware& firmware, double celsius, double arm_mass,
                   double length, double q0, double w0, const EstimatorSettings& settings = {});
  // `goal` is the command that has reached the motor in this step, `measured` the angle after the step.
  void update(double goal, bool on, double measured);
  double angle() const { return x_[0]; }
  double mass() const { return x_[2]; }
  double mass_sigma() const { return std::sqrt(P_[2][2]); }
  double surprise() const {
    return surprise_;
  }  // squared innovation in units of its expected variance, smoothed

 private:
  static constexpr int N = 3;
  Servo servo_;
  double arm_mass_, length_;
  EstimatorSettings settings_;
  std::array<double, N> x_{};
  std::array<std::array<double, N>, N> P_{};
  double surprise_ = 1;
};

}  // namespace twin
