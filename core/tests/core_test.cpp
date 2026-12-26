#include <gtest/gtest.h>

#include <limits>
#include <random>

#include "twin/estimator.hpp"
#include "twin/loop.hpp"

using namespace twin;

namespace {

MotorParams plain_motor() {
  MotorParams p;
  p.kt = 0.7, p.kt_emf = 0.7, p.resistance = 12, p.armature = 4e-4;
  p.command_delay = 0;
  return p;
}

ServoModel model_of(const MotorParams& p) { return ServoModel::classical(&p.kt); }

constexpr Firmware kFirmware{6.9, 0.0115, 0.99, 12};

}  // namespace

TEST(Servo, StallTorqueFollowsOhmsLaw) {
  const auto m = model_of(plain_motor());
  const Servo s(&m, kFirmware, 40);
  EXPECT_NEAR(s.motor_torque(1, 0), 0.7 * 12 / 12, 1e-12);
  EXPECT_NEAR(s.motor_torque(0, 2), -0.7 * 0.7 * 2 / 12, 1e-12);  // a turning motor without voltage brakes
}

TEST(Servo, DutyHasDeadbandAndLimit) {
  const auto m = model_of(plain_motor());
  const Servo s(&m, kFirmware, 40);
  EXPECT_EQ(s.duty(0.5 * kDeadband, 0, 0), 0);
  EXPECT_EQ(s.duty(3, 0, 0), 0.99);
  EXPECT_EQ(s.duty(-3, 0, 0), -0.99);
  EXPECT_EQ(s.duty(3, 0, 0, false), 0);
}

TEST(Servo, HotMotorIsWeaker) {
  auto p = plain_motor();
  p.warm_r = 0.04;
  const auto m = model_of(p);
  EXPECT_LT(Servo(&m, kFirmware, 60).motor_torque(1, 0), Servo(&m, kFirmware, 30).motor_torque(1, 0));
}

TEST(Bench, FrictionHoldsASmallLoadExactly) {
  auto p = plain_motor();
  p.friction_base = 0.05;
  const auto m = model_of(p);
  Servo s(&m, kFirmware, 40);
  BenchState state{0.1, 0};
  for (int i = 0; i < 1000; ++i) bench_step(s, {0.2, 0.002}, 0, false, kBenchStep, state);
  EXPECT_EQ(state.q, 0.1);
}

TEST(Bench, FreePendulumKeepsItsEnergy) {
  auto p = plain_motor();
  p.kt = p.kt_emf = 0;
  const auto m = model_of(p);
  Servo s(&m, kFirmware, 40);
  const Load load{0.2, 0.002};
  const double inertia = load.inertia + p.armature;
  auto energy = [&](const BenchState& b) {
    return 0.5 * inertia * b.w * b.w + load.weight * (1 - std::cos(b.q));
  };
  BenchState state{0.5, 0};
  const double before = energy(state);
  for (int i = 0; i < 4000; ++i) bench_step(s, load, 0, false, kBenchStep / 10, state);
  EXPECT_NEAR(energy(state) / before, 1, 0.02);
}

TEST(Bench, DelayBetweenTwoSteps) {
  const double goal[] = {0, 1, 2, 3, 4};
  EXPECT_NEAR(delayed(goal, 3, 0, 0.005), 3, 1e-12);
  EXPECT_NEAR(delayed(goal, 3, 0.0025, 0.005), 2.5, 1e-12);
  EXPECT_NEAR(delayed(goal, 3, 0.0075, 0.005), 1.5, 1e-12);
  EXPECT_NEAR(delayed(goal, 0, 0.0075, 0.005), 0, 1e-12);
}

TEST(Estimator, FindsAPayloadItWasNotToldAbout) {
  auto p = plain_motor();
  p.friction_base = 0.02;
  p.load_motor = 0.2;
  const auto m = model_of(p);
  Servo real(&m, kFirmware, 40);
  std::mt19937 rng(1);
  std::normal_distribution<double> noise(0, 0.001);
  BenchState state{0, 0};
  PayloadEstimator e(&m, kFirmware, 40, 0.01, 0.15, 0, 0);
  for (int i = 0; i < 1000; ++i) {
    const double goal = 0.8 * std::sin(0.02 * i);
    bench_step(real, Load::pendulum(0.23, 0.01, 0.15), goal, true, kBenchStep, state);
    e.update(goal, true, state.q + noise(rng));
  }
  EXPECT_NEAR(e.mass(), 0.23, 0.01);
  EXPECT_LT(std::abs(e.mass() - 0.23), 3 * e.mass_sigma());
}

TEST(Leg, InverseKinematicsReturnsToTheSamePoint) {
  std::mt19937 rng(2);
  std::uniform_real_distribution<double> u(-1, 1);
  const Geometry g;
  for (int i = 0; i < 2000; ++i) {
    const bool left = i % 2;
    const double x = 0.05 * u(rng), y = (left ? 1 : -1) * g.side + 0.03 * u(rng), z = -0.115 + 0.025 * u(rng);
    double q[3], back[3];
    ASSERT_TRUE(leg_ik(g, left, x, y, z, q));
    leg_fk(g, left, q, back);
    EXPECT_NEAR(back[0], x, 1e-9);
    EXPECT_NEAR(back[1], y, 1e-9);
    EXPECT_NEAR(back[2], z, 1e-9);
  }
}

TEST(Leg, PointOutOfReachIsReported) {
  double q[3];
  EXPECT_FALSE(leg_ik({}, true, 0, 0.035, -0.5, q));
  for (double v : q) EXPECT_TRUE(std::isfinite(v));
}

class SafetyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (int i = 0; i < kJoints; ++i) sensors.q[i] = wanted[i] = i % 3 == 2 ? -1.2 : i % 3 == 1 ? 0.6 : 0.0;
  }
  Sensors sensors;
  Goals wanted{};
  SafetyFilter filter;
};

TEST_F(SafetyTest, LimitsRateAndRange) {
  filter.filter(wanted, sensors, 30, 0, kControlStep);
  wanted[1] = 9;
  double last = 0.6;
  for (int i = 0; i < 50; ++i) {
    const double now = filter.filter(wanted, sensors, 30, 0, kControlStep)[1];
    EXPECT_LE(now - last, 12 * kControlStep + 1e-12);
    last = now;
  }
  EXPECT_NEAR(last, SafetyLimits{}.high[1], 1e-12);
  EXPECT_TRUE(filter.motors_on());
}

TEST_F(SafetyTest, StartsWhereTheJointsAre) {
  wanted[1] = 1.5;
  EXPECT_NEAR(filter.filter(wanted, sensors, 30, 0, kControlStep)[1], 0.6 + 12 * kControlStep, 1e-12);
}

TEST_F(SafetyTest, EveryFaultStaysUntilReset) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  Sensors tilted = sensors, broken = sensors;
  tilted.pitch = -1;
  broken.q[4] = nan;
  struct Case {
    Sensors s;
    double celsius, silence;
    Fault fault;
  };
  for (const Case& c : {Case{tilted, 30, 0, Fault::kTilt}, Case{sensors, 80, 0, Fault::kHeat},
                        Case{sensors, 30, 0.2, Fault::kSilence}, Case{sensors, 30, nan, Fault::kSilence},
                        Case{sensors, nan, 0, Fault::kBadNumber}, Case{broken, 30, 0, Fault::kBadNumber}}) {
    filter.reset();
    filter.filter(wanted, sensors, 30, 0, kControlStep);
    const Goals held = filter.filter(wanted, c.s, c.celsius, c.silence, kControlStep);
    EXPECT_EQ(filter.fault(), c.fault);
    for (double v : held) EXPECT_TRUE(std::isfinite(v));
    filter.filter(wanted, sensors, 30, 0, kControlStep);  // everything is fine again, yet the motors stay off
    EXPECT_FALSE(filter.motors_on());
  }
}

TEST_F(SafetyTest, BrokenFirstReadingNeverBecomesAGoal) {
  sensors.q[0] = std::numeric_limits<double>::quiet_NaN();
  filter.filter(wanted, sensors, 30, 0, kControlStep);
  EXPECT_EQ(filter.fault(), Fault::kBadNumber);
  EXPECT_FALSE(filter.motors_on());
}

TEST(Loop, SwitchesTheMotorsOffWhenTheRobotFalls) {
  struct Falling : RobotPort {
    int cycles = 0, writes = 0;
    bool on = true;
    Reading read() override {
      Reading r;
      r.sensors.roll = 0.2 * cycles++;
      return r;
    }
    void write(const Goals&) override { ++writes; }
    void motors(bool state) override { on = state; }
  } robot;
  const double policy[kPolicy] = {};
  Trot trot(policy);
  SafetyFilter safety;
  int cycles = 0;
  while (control_cycle(robot, trot, safety, {}) && cycles < 100) ++cycles;
  EXPECT_EQ(robot.writes, 5);  // roll 0 to 0.8 is allowed
  EXPECT_FALSE(robot.on);
  EXPECT_EQ(safety.fault(), Fault::kTilt);
}
