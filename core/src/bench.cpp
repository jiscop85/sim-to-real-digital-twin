#include "twin/bench.hpp"

namespace twin {

double delayed(const double* goal, int i, double delay, double dt) {
  const double whole = std::floor(delay / dt), part = delay / dt - whole;
  const int now = i - static_cast<int>(whole);
  return (1 - part) * goal[std::max(0, now)] + part * goal[std::max(0, now - 1)];
}

void bench_step(Servo& servo, const Load& load, double goal, bool on, double dt, BenchState& s) {
  const auto& p = servo.params();
  const double inertia = load.inertia + p.armature;
  const double external = -load.weight * std::sin(s.q + p.q_offset);
  const double motor = servo.motor_torque(servo.duty(goal, s.q, s.w, on), s.w);
  const double total = motor + external + servo.extra_torque(motor, external, s.w);
  const double stop = inertia / dt * s.w + total;  // torque that would stop the joint within this step
  const double limit = servo.friction_limit(motor, external, s.w, sign(stop));
  s.w = std::clamp(s.w + dt / inertia * (total - std::clamp(stop, -limit, limit)), -100.0, 100.0);
  s.q += dt * s.w;
}

void replay(const ServoModel& model, const Firmware& firmware, const Load& load, double celsius, int n,
            const double* goal, const double* on, double q0, double w0, double* q_out) {
  Servo servo(&model, firmware, celsius);
  BenchState s{q0, w0};
  for (int i = 0; i < n; ++i) {
    q_out[i] = s.q;
    bench_step(servo, load, delayed(goal, i, model.motor.command_delay, kBenchStep), on[i] > 0.5, kBenchStep,
               s);
  }
}

}  // namespace twin
