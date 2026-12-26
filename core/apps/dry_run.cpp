// The control loop in real time, exactly as it would run on a robot, but connected to the simulator.
//   dry_run models/quadruped.xml policy.txt servos.txt [seconds] [speed]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <thread>

#include "twin/world.hpp"

using Clock = std::chrono::steady_clock;

static std::vector<double> numbers(const char* path) {
  std::ifstream f(path);
  return {std::istream_iterator<double>(f), {}};
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::puts("usage: dry_run robot.xml policy.txt servos.txt [seconds] [speed]");
    return 2;
  }
  const double seconds = argc > 4 ? std::atof(argv[4]) : 10, speed = argc > 5 ? std::atof(argv[5]) : 0.2;
  const auto policy = numbers(argv[2]), motors = numbers(argv[3]);
  char error[500] = "";
  mjModel* robot = mj_loadXML(argv[1], nullptr, error, sizeof error);
  if (!robot || policy.size() != twin::kPolicy || motors.size() != 3 * twin::kMotorParams) {
    std::fprintf(stderr, "cannot start: %s\n", robot ? "wrong number of values in policy or servos" : error);
    return 1;
  }
  std::vector<twin::ServoModel> servos;
  for (int i = 0; i < 3; ++i)
    servos.push_back(twin::ServoModel::classical(motors.data() + i * twin::kMotorParams));
  twin::WorldSettings settings;
  for (int i = 0; i < twin::kJoints; ++i) settings.model[i] = i % 3;
  settings.celsius.fill(40);
  settings.strength.fill(1);
  std::vector<double> work, late;
  int code = 0;
  {
    twin::World world(robot, &servos, settings);
    twin::Trot trot(policy.data());
    twin::SafetyFilter safety;
    const auto step =
        std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(twin::kControlStep));
    auto next = Clock::now();
    const twin::Command command{speed, 0};
    for (long i = 0, n = std::lround(seconds / twin::kControlStep); i < n; ++i) {
      std::this_thread::sleep_until(next);
      const auto begin = Clock::now();
      late.push_back(std::chrono::duration<double, std::micro>(begin - next).count());
      const bool on = twin::control_cycle(world, trot, safety, command);
      work.push_back(std::chrono::duration<double, std::micro>(Clock::now() - begin).count());
      if (!on) {
        std::printf("motors off after %.2f s: %s\n", i * twin::kControlStep,
                    twin::fault_name(safety.fault()));
        code = 3;
        break;
      }
      world.advance(twin::kControlStep);  // the simulator plays the part of the robot
      next += step;
    }
    const auto r = world.result(command);
    auto top = [](std::vector<double> v, double share) {
      std::sort(v.begin(), v.end());
      return v[static_cast<size_t>(share * (v.size() - 1))];
    };
    std::printf("walked %.2f s at %.3f m/s (commanded %.3f)\n", r.time, r.speed, speed);
    std::printf("controller and safety check: median %.1f us, 99 %% below %.1f us of %.0f us\n",
                top(work, 0.5), top(work, 0.99), 1e6 * twin::kControlStep);
    std::printf("start of a cycle: 99 %% less than %.0f us late\n", top(late, 0.99));
  }
  mj_deleteModel(robot);
  return code;
}
