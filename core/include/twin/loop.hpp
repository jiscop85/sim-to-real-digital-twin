// Control loop: read, decide, check, write. The same function drives the simulated and a real robot.
#pragma once

#include "twin/hal.hpp"
#include "twin/safety.hpp"

namespace twin {

// One cycle. Returns false once the safety filter has switched the motors off.
inline bool control_cycle(RobotPort& robot, Trot& controller, SafetyFilter& safety, const Command& command) {
  const Reading r = robot.read();
  const Goals wanted = controller.step(r.sensors, command);
  const Goals safe = safety.filter(wanted, r.sensors, r.hottest, r.silence, kControlStep);
  if (!safety.motors_on()) {
    robot.motors(false);
    return false;
  }
  robot.write(safe);
  return true;
}

}  // namespace twin
