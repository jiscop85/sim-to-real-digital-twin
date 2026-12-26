// The quadruped in MuJoCo, with every joint driven by a servo model.
#pragma once

#include <mujoco/mujoco.h>

#include <deque>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "twin/actuator.hpp"
#include "twin/loop.hpp"

namespace twin {

// Everything that may differ between the simulator used for training and the place where the controller is
// used.
struct WorldSettings {
  std::array<int, kJoints> model{};        // which servo model drives each joint
  std::array<double, kJoints> celsius{};   // temperature of each motor
  std::array<double, kJoints> strength{};  // factor on the torque of each motor (1 = as identified)
  double gain = 6.875, volts = 12;         // firmware gain (duty/rad), supply
  double action_delay = 0;                 // s, from the controller to the servos
  double sensor_delay = 0;                 // s, from the sensors to the controller
  double friction = 0.8;                   // of the ground
  double payload = 0, payload_x = 0;       // kg on the back, and how far forward (m)
  double slope_x = 0, slope_y = 0;         // rad
  double gyro_noise = 0, angle_noise = 0, yaw_drift = 0;  // rad/s, rad, rad/s
  double push = 0, push_time = 0;  // sideways change of speed (m/s) and when it happens (s)
  double joint_offset = 0;         // rad, standard deviation of the zero position of the joints
  unsigned seed = 0;
};

struct Result {
  double fell = 0, time = 0, speed = 0, lateral = 0, yaw = 0;  // speed along the commanded direction, m/s
  double power = 0;                                            // electrical, W
  double tracking = 0;   // rms difference between joint goal and angle, rad
  double tilt = 0;       // rms of roll and pitch, rad
  double saturated = 0;  // share of the time in which at least one motor gets the full voltage
};

class World : public RobotPort {
 public:
  World(const mjModel* model, const std::vector<ServoModel>* servos, const WorldSettings& settings);
  ~World() override;
  World(const World&) = delete;
  World& operator=(const World&) = delete;

  Reading read() override;
  void write(const Goals& goals) override;
  void motors(bool on) override { on_ = on; }
  void advance(double seconds);
  bool fallen() const;
  Result result(const Command& c) const;
  const mjData* data() const { return data_; }
  double time() const { return data_->time; }

 private:
  void apply_drive();
  mjModel* model_;
  mjData* data_;
  WorldSettings settings_;
  std::vector<Servo> servos_;
  std::deque<std::pair<double, Goals>> commands_;
  std::deque<std::pair<double, Sensors>> history_;
  Goals active_{};
  std::array<double, kJoints> offset_{};
  std::mt19937 rng_;
  std::normal_distribution<double> normal_;
  bool on_ = true, pushed_ = false;
  double energy_ = 0, tracking_ = 0, tilt_ = 0, saturated_ = 0, yaw_error_ = 0;
  double start_time_ = 0, start_x_ = 0, start_y_ = 0;
  bool measuring_ = false;
  long samples_ = 0;
};

constexpr double kWarmUp = 1.5;  // s, standing and starting; not part of the result

// Lets the controller walk for `seconds`. `log`, if given, receives qpos (19 numbers) at 50 Hz.
Result walk(const mjModel* model, const std::vector<ServoModel>& servos, const WorldSettings& settings,
            const double* policy, const Command& command, double seconds, double* log = nullptr);

}  // namespace twin
