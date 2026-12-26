// Border between the controller and a robot. The simulator implements it here; a driver for real servos would
// implement the same three functions. This repository contains no such driver and never moves hardware.
#pragma once

#include "twin/controller.hpp"

namespace twin {

struct Reading {
  Sensors sensors;
  double hottest = 25;  // degrees Celsius
  double silence = 0;   // seconds since the sensors answered last
};

class RobotPort {
 public:
  virtual ~RobotPort() = default;
  virtual Reading read() = 0;
  virtual void write(const Goals& goals) = 0;
  virtual void motors(bool on) = 0;
};

}  // namespace twin
