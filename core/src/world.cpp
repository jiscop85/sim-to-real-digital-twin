#include "twin/world.hpp"

namespace twin {
namespace {

constexpr int kFirstDof = 6, kFirstQ = 7;

void attitude(const mjtNum* q, double* roll, double* pitch, double* yaw) {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  *roll = std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
  *pitch = std::asin(std::clamp(2 * (w * y - z * x), -1.0, 1.0));
  *yaw = std::atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

}  // namespace

World::World(const mjModel* model, const std::vector<ServoModel>* servos, const WorldSettings& s)
    : model_(mj_copyModel(nullptr, model)), settings_(s), rng_(s.seed) {
  const int trunk = mj_name2id(model_, mjOBJ_BODY, "trunk");
  for (int g = 0; g < model_->ngeom; ++g) model_->geom_friction[3 * g] = s.friction;
  if (s.payload > 0) {  // a flat box on the back
    const double before = model_->body_mass[trunk], mass = before + s.payload;
    mjtNum* centre = model_->body_ipos + 3 * trunk;
    const double at[3] = {s.payload_x, 0, 0.04};
    for (int i = 0; i < 3; ++i) centre[i] = (before * centre[i] + s.payload * at[i]) / mass;
    model_->body_mass[trunk] = mass;
    for (int i = 0; i < 3; ++i) model_->body_inertia[3 * trunk + i] += s.payload * 0.0015;
  }
  model_->opt.gravity[0] = -9.80665 * std::sin(s.slope_x);
  model_->opt.gravity[1] = -9.80665 * std::sin(s.slope_y);
  model_->opt.gravity[2] = -9.80665 * std::cos(std::hypot(s.slope_x, s.slope_y));
  for (int i = 0; i < kJoints; ++i) {
    const int dof = kFirstDof + i;
    const ServoModel& m = (*servos)[s.model[i]];
    servos_.emplace_back(&m, Firmware{s.gain, 0.0115, 0.99, s.volts}, s.celsius[i]);
    model_->dof_armature[dof] = m.motor.armature;
    model_->dof_frictionloss[dof] = 0.01;
    offset_[i] = s.joint_offset * normal_(rng_);
  }
  mj_setConst(model_, data_ = mj_makeData(model_));
  mj_resetDataKeyframe(model_, data_, 0);
  for (int i = 0; i < kJoints; ++i) active_[i] = data_->qpos[kFirstQ + i];
  mj_forward(model_, data_);
}

World::~World() {
  mj_deleteData(data_);
  mj_deleteModel(model_);
}

Reading World::read() {
  Sensors now;
  attitude(data_->qpos + 3, &now.roll, &now.pitch, &now.yaw);
  now.yaw += settings_.yaw_drift * data_->time;
  now.roll += settings_.angle_noise * normal_(rng_);
  now.pitch += settings_.angle_noise * normal_(rng_);
  for (int i = 0; i < 3; ++i) now.gyro[i] = data_->qvel[3 + i] + settings_.gyro_noise * normal_(rng_);
  for (int i = 0; i < kJoints; ++i) now.q[i] = data_->qpos[kFirstQ + i] - offset_[i];
  history_.emplace_back(data_->time, now);
  while (history_.size() > 1 && history_[1].first <= data_->time - settings_.sensor_delay + 1e-9)
    history_.pop_front();
  Reading r;
  r.sensors = history_.front().second;
  r.hottest = *std::max_element(settings_.celsius.begin(), settings_.celsius.end());
  return r;
}

void World::write(const Goals& goals) {
  double inside = 0;  // delay within the servos, averaged over the joints
  for (const Servo& s : servos_) inside += s.params().command_delay / kJoints;
  commands_.emplace_back(data_->time + settings_.action_delay + inside, goals);
}

void World::apply_drive() {
  // The friction limit and the outside torque enter MuJoCo as they were one physics step (2 ms) ago.
  while (!commands_.empty() && commands_.front().first <= data_->time + 1e-9) {
    active_ = commands_.front().second;
    commands_.pop_front();
  }
  // Part of the constraint forces that comes from dry friction in the joints; the rest is contact.
  std::array<double, kJoints> dry{};
  for (int e = 0; e < data_->nefc; ++e)
    if (data_->efc_type[e] == mjCNSTR_FRICTION_DOF) dry[data_->efc_id[e] - kFirstDof] += data_->efc_force[e];
  bool limit = false;
  double power = 0, miss = 0;
  for (int i = 0; i < kJoints; ++i) {
    const int dof = kFirstDof + i;
    const double q = data_->qpos[kFirstQ + i], w = data_->qvel[dof], goal = active_[i] + offset_[i];
    miss += (goal - q) * (goal - q);
    Servo& servo = servos_[i];
    const double duty = servo.duty(goal, q, w, on_);
    limit |= std::abs(duty) >= 0.99;
    const double motor = servo.motor_torque(duty, w) * settings_.strength[i];
    const double external = -data_->qfrc_bias[dof] + data_->qfrc_constraint[dof] - dry[i];
    const double side = std::abs(w) > 0.02 ? sign(w) : sign(motor + external);
    model_->dof_frictionloss[dof] = std::max(1e-4, servo.friction_limit(motor, external, w, side));
    power += std::max(0.0, settings_.volts * duty * servo.current(duty, w));
    data_->qfrc_applied[dof] = motor + servo.extra_torque(motor, external, w);
  }
  if (measuring_) {
    double roll, pitch, yaw;
    attitude(data_->qpos + 3, &roll, &pitch, &yaw);
    energy_ += power;
    tracking_ += miss / kJoints;
    tilt_ += roll * roll + pitch * pitch;
    saturated_ += limit;
    ++samples_;
  }
}

void World::advance(double seconds) {
  const double until = data_->time + seconds - 1e-9;
  while (data_->time < until) {
    if (!measuring_ && data_->time >= kWarmUp - 1e-9) {
      measuring_ = true;
      start_time_ = data_->time;
      start_x_ = data_->qpos[0];
      start_y_ = data_->qpos[1];
    }
    if (settings_.push != 0 && !pushed_ && data_->time >= settings_.push_time) {
      data_->qvel[1] += settings_.push;
      pushed_ = true;
    }
    apply_drive();
    mj_step(model_, data_);
  }
}

bool World::fallen() const {
  double roll, pitch, yaw;
  attitude(data_->qpos + 3, &roll, &pitch, &yaw);
  return data_->qpos[2] < 0.06 || std::abs(roll) > 0.8 || std::abs(pitch) > 0.8 ||
         !std::isfinite(data_->qpos[2]);
}

Result World::result(const Command& c) const {
  Result r;
  const double n = std::max<long>(1, samples_), t = std::max(1e-6, data_->time - start_time_);
  const double dx = data_->qpos[0] - start_x_, dy = data_->qpos[1] - start_y_;
  double roll, pitch, yaw;
  attitude(data_->qpos + 3, &roll, &pitch, &yaw);
  r.fell = fallen();
  r.time = data_->time;
  if (measuring_) {
    r.speed = (dx * std::cos(c.yaw) + dy * std::sin(c.yaw)) / t;
    r.lateral = (-dx * std::sin(c.yaw) + dy * std::cos(c.yaw)) / t;
  }
  r.yaw = std::remainder(yaw - c.yaw, 2 * M_PI);
  r.power = energy_ / n;
  r.tracking = std::sqrt(tracking_ / n);
  r.tilt = std::sqrt(tilt_ / n);
  r.saturated = saturated_ / n;
  return r;
}

Result walk(const mjModel* model, const std::vector<ServoModel>& servos, const WorldSettings& settings,
            const double* policy, const Command& command, double seconds, double* log) {
  World world(model, &servos, settings);
  Trot trot(policy);
  SafetyFilter safety;
  for (int i = 0, n = static_cast<int>(std::lround(seconds / kControlStep)); i < n; ++i) {
    if (log) std::copy(world.data()->qpos, world.data()->qpos + 19, log + 19 * i);
    if (!control_cycle(world, trot, safety, command) || world.fallen()) {
      Result r = world.result(command);
      r.fell = 1;
      if (log)
        for (int k = i + 1; k < n; ++k) {  // keep filming the fall, with the motors off
          world.advance(kControlStep);
          std::copy(world.data()->qpos, world.data()->qpos + 19, log + 19 * k);
        }
      return r;
    }
    world.advance(kControlStep);
  }
  return world.result(command);
}

}  // namespace twin
