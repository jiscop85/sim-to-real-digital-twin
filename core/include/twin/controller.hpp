// Walking controller: a trot whose foot paths are corrected by the inertial sensor. It knows nothing about
// the simulator; the same code would run on the robot.
#pragma once

#include <array>
#include <cmath>

namespace twin {

constexpr int kLegs = 4;     // front left, front right, rear left, rear right
constexpr int kJoints = 12;  // abduction, hip, knee of every leg
constexpr int kPolicy = 20;
constexpr double kControlStep = 0.02;

struct Geometry {
  double hip_x = 0.095, hip_y = 0.045, side = 0.035, thigh = 0.08, shank = 0.08;
};

struct Sensors {
  double roll = 0, pitch = 0, yaw = 0;  // rad
  std::array<double, 3> gyro{};         // rad/s, body frame
  std::array<double, kJoints> q{};      // rad
};

using Goals = std::array<double, kJoints>;

// Joint angles that put a foot at (x, y, z), measured from the abduction axis. Returns false if it is out of
// reach; the angles then belong to the closest reachable point in the same direction.
bool leg_ik(const Geometry& g, bool left, double x, double y, double z, double* q);
void leg_fk(const Geometry& g, bool left, const double* q, double* xyz);

struct Command {
  double speed = 0.2, yaw = 0;  // m/s, rad
};

class Trot {
 public:
  // `policy` holds kPolicy numbers in [-1, 1]; each is mapped to its own physical range.
  Trot(const double* policy, const Geometry& geometry = {});
  Goals step(const Sensors& s, const Command& c);
  void reset() { time_ = phase_ = 0; }
  static const char* name(int i);
  static double physical(int i, double unit);

 private:
  std::array<double, kPolicy> p_{};
  Geometry geometry_;
  double time_ = 0, phase_ = 0;
};

}  // namespace twin
