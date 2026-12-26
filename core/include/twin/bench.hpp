// The test bench of the recordings: one servo that swings a pendulum.
#pragma once

#include "twin/actuator.hpp"

namespace twin {

constexpr double kGravity = 9.80665;
constexpr double kBenchStep = 0.005;  // seconds; the recordings and the identification use this step

struct Load {
  double weight = 0;   // torque of gravity with the arm horizontal, Nm
  double inertia = 0;  // kg m^2
  static Load pendulum(double mass, double arm_mass, double length) {
    return {(mass + arm_mass / 2) * kGravity * length, (mass + arm_mass / 3) * length * length};
  }
};

// One step of servo and pendulum. Friction stops the joint within the step if it can, so standstill is exact.
struct BenchState {
  double q = 0, w = 0;
};
void bench_step(Servo& servo, const Load& load, double goal, bool on, double dt, BenchState& s);

// Movement of a whole recording from the commands alone.
void replay(const ServoModel& model, const Firmware& firmware, const Load& load, double celsius, int n,
            const double* goal, const double* on, double q0, double w0, double* q_out);

// Command sequence shifted by a time that need not be a whole number of steps.
double delayed(const double* goal, int i, double delay, double dt);

}  // namespace twin
