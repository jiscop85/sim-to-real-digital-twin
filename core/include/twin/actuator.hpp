// Model of a position-controlled servo: firmware loop, DC motor, load-dependent dry friction, temperature.
//
// The equations follow BAM (Duclusaud et al. 2024) with friction model M6 and the firmware model that
// MangDang published for the MD300. Two forms exist: "classical" (M6 with temperature) and "network" (a small
// network sets the friction limit and a small extra torque). Both were fitted to recordings of the real
// motor.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace twin {

constexpr double kDegree = M_PI / 180;
constexpr double kDeadband = 0.1 * kDegree;
constexpr int kMotorParams = 22;
constexpr int kMemory = 4;

// Order of the flat parameter vector that Python passes.
struct MotorParams {
  double kt = 0.7, kt_emf = 0.7, resistance = 13, armature = 4.5e-4, error_gain_ratio = 1, kd_ratio = 1;
  double q_offset = 0, command_delay = 0.003;
  double friction_base = 0, friction_viscous = 0, friction_stribeck = 0;
  double load_motor = 0, load_external = 0, load_motor_stribeck = 0, load_external_stribeck = 0;
  double load_motor_quad = 0, load_external_quad = 0, dtheta_stribeck = 0.5, alpha = 5;
  double warm_kt = 0, warm_r = 0, warm_friction = 0;  // relative change for every 10 degrees above 40 C

  static MotorParams from(const double* v) {
    MotorParams p;
    std::copy(v, v + kMotorParams, &p.kt);
    return p;
  }
};
static_assert(sizeof(MotorParams) == kMotorParams * sizeof(double));

// Tanh network with two hidden layers.
class Mlp {
 public:
  Mlp() = default;
  Mlp(const double* weights, int in, int hidden, int out);
  static int size(int in, int hidden, int out) {
    return (in + 1) * hidden + (hidden + 1) * hidden + (hidden + 1) * out;
  }
  void operator()(const double* x, double* y) const;

 private:
  int in_ = 0, hidden_ = 0, out_ = 0;
  std::vector<double> w_;
};

constexpr int kHidden = 24;

struct ServoModel {
  MotorParams motor;
  bool learned = false;
  Mlp friction, torque;

  static int network_size() {
    return Mlp::size(6, kHidden, 4) + Mlp::size(4 + kMemory, kHidden, 1 + kMemory);
  }
  static ServoModel classical(const double* params);
  static ServoModel network(const double* params, const double* weights);
};

// Settings of the servo firmware; gains in duty per radian and duty per radian per second.
struct Firmware {
  double gain = 6.875, damping = 0.0115, max_duty = 0.99, volts = 12;
};

// State and equations of one servo. `external` is the torque that the load puts on the joint.
class Servo {
 public:
  Servo() = default;
  Servo(const ServoModel* model, const Firmware& firmware, double celsius)
      : model_(model), firmware_(firmware), warmth_((celsius - 40) / 10) {}

  double duty(double goal, double q, double w, bool on = true) const;
  double motor_torque(double duty, double w) const;
  double current(double duty, double w) const;  // through the winding, amperes
  // Largest torque with which friction can resist a movement in the direction `sign`.
  double friction_limit(double motor, double external, double w, double sign) const;
  // Additional torque of the network model; also advances its memory.
  double extra_torque(double motor, double external, double w);
  void set_celsius(double c) { warmth_ = (c - 40) / 10; }
  const MotorParams& params() const { return model_->motor; }

 private:
  const ServoModel* model_ = nullptr;
  Firmware firmware_;
  double warmth_ = 0;
  std::array<double, kMemory> memory_{};
};

inline double sign(double x) { return (x > 0) - (x < 0); }

}  // namespace twin
