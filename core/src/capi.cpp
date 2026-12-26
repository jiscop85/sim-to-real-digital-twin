// Flat C interface for Python (ctypes).
#include <atomic>
#include <cstring>
#include <thread>

#include "twin/estimator.hpp"
#ifdef TWIN_WITH_MUJOCO
#include "twin/world.hpp"
#else
#include "twin/loop.hpp"
#endif

using namespace twin;

extern "C" {

int twin_motor_params() { return kMotorParams; }
int twin_network_size() { return ServoModel::network_size(); }
int twin_policy_size() { return kPolicy; }
const char* twin_policy_name(int i) { return Trot::name(i); }
double twin_policy_value(int i, double unit) { return Trot::physical(i, unit); }

void* twin_model_new(const double* params, const double* weights) {
  return new ServoModel(weights ? ServoModel::network(params, weights) : ServoModel::classical(params));
}
void twin_model_free(void* m) { delete static_cast<ServoModel*>(m); }

// firmware: gain, damping, max_duty, volts. load: weight, inertia.
void twin_replay(void* model, const double* firmware, const double* load, double celsius, int n,
                 const double* goal, const double* on, double q0, double w0, double* out) {
  replay(*static_cast<ServoModel*>(model), {firmware[0], firmware[1], firmware[2], firmware[3]},
         {load[0], load[1]}, celsius, n, goal, on, q0, w0, out);
}

// out: angle, mass, sigma of the mass, surprise for every step.
void twin_estimate(void* model, const double* firmware, double celsius, double arm_mass, double length, int n,
                   const double* goal, const double* on, const double* measured, double w0,
                   const double* settings, double* out) {
  const auto* m = static_cast<ServoModel*>(model);
  EstimatorSettings s;
  std::copy(settings, settings + 6, &s.mass0);
  PayloadEstimator e(m, {firmware[0], firmware[1], firmware[2], firmware[3]}, celsius, arm_mass, length,
                     measured[0], w0, s);
  for (int i = 0; i < n; ++i) {
    if (i > 0)
      e.update(delayed(goal, i - 1, m->motor.command_delay, kBenchStep), on[i - 1] > 0.5, measured[i]);
    const double row[4] = {e.angle(), e.mass(), e.mass_sigma(), e.surprise()};
    std::copy(row, row + 4, out + 4 * i);
  }
}

int twin_ik(int left, const double* xyz, double* q) { return leg_ik({}, left, xyz[0], xyz[1], xyz[2], q); }
void twin_fk(int left, const double* q, double* xyz) { leg_fk({}, left, q, xyz); }

// One call of the safety filter for a sequence; faults holds the state after every step.
void twin_safety(int n, const double* wanted, const double* q, const double* tilt, const double* celsius,
                 const double* silence, double* out, int* faults) {
  SafetyFilter filter;
  for (int i = 0; i < n; ++i) {
    Goals g;
    Sensors s;
    std::copy(wanted + 12 * i, wanted + 12 * i + 12, g.begin());
    std::copy(q + 12 * i, q + 12 * i + 12, s.q.begin());
    s.roll = tilt[i];
    const Goals safe = filter.filter(g, s, celsius[i], silence[i], kControlStep);
    std::copy(safe.begin(), safe.end(), out + 12 * i);
    faults[i] = static_cast<int>(filter.fault());
  }
}

#ifdef TWIN_WITH_MUJOCO
int twin_has_robot() { return 1; }

void* twin_robot_load(const char* path, char* error, int size) {
  return mj_loadXML(path, nullptr, error, size);
}
void twin_robot_free(void* m) { mj_deleteModel(static_cast<mjModel*>(m)); }

constexpr int kWorldNumbers = 3 * kJoints + 16, kResultNumbers = 9;
int twin_world_numbers() { return kWorldNumbers; }

static WorldSettings unpack(const double* v) {
  WorldSettings s;
  for (int& m : s.model) m = static_cast<int>(*v++);
  for (double& c : s.celsius) c = *v++;
  for (double& c : s.strength) c = *v++;
  for (double* f : {&s.gain, &s.volts, &s.action_delay, &s.sensor_delay, &s.friction, &s.payload,
                    &s.payload_x, &s.slope_x, &s.slope_y, &s.gyro_noise, &s.angle_noise, &s.yaw_drift,
                    &s.push, &s.push_time, &s.joint_offset})
    *f = *v++;
  s.seed = static_cast<unsigned>(*v);
  return s;
}

// Runs `count` walks on `threads` threads. commands: speed and yaw. log may be null, else 19 x steps numbers
// each.
void twin_walk(void* robot, void** models, int n_models, int count, const double* worlds,
               const double* policies, const double* commands, double seconds, int threads, double* results,
               double* log) {
  std::vector<ServoModel> servos;
  for (int i = 0; i < n_models; ++i) servos.push_back(*static_cast<ServoModel*>(models[i]));
  const long rows = std::lround(seconds / kControlStep);
  std::atomic<int> next{0};
  auto work = [&] {
    for (int i; (i = next++) < count;) {
      const Result r = walk(static_cast<mjModel*>(robot), servos, unpack(worlds + kWorldNumbers * i),
                            policies + kPolicy * i, {commands[2 * i], commands[2 * i + 1]}, seconds,
                            log ? log + 19 * rows * i : nullptr);
      std::memcpy(results + kResultNumbers * i, &r, sizeof r);
    }
  };
  static_assert(sizeof(Result) == kResultNumbers * sizeof(double));
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
}
#else
int twin_has_robot() { return 0; }
#endif

}  // extern "C"
