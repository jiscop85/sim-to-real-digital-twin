# Sim-to-real robotics and digital twin

A digital twin of a real servo, checked on recordings of the real motor, and a walking controller that is trained with this twin and then tested in worlds it has never seen.

<img src="docs/demo.webp" width="100%" alt="Left: a recorded servo swings a pendulum, the digital twin follows it and finds the payload of 248 grams. Right: a four-legged robot walks in simulation.">

| | |
| --- | --- |
| Angle error of the twin on held-out recordings, from the commands alone | **11 to 14 mrad**, a fitted spring and damper has 26 to 30 |
| Payload found from the movement alone, no force sensor | **6.7 g** mean error, payloads of 0 to 266 g |
| Walks at the right speed in unseen worlds | **55 %** when trained with the twin and varied worlds, 21 to 29 % otherwise |
| Controller and safety check | about 10 µs per cycle of 20 ms, C++17 |

**What is real and what is simulated.** The motor results come from recordings of a real MD300 servo, the kind that drives small walking robots. The robot results are simulation. The robot does not exist as hardware, and this repository contains no driver that could move any.

## Try it

Linux or macOS with Python 3.10 or newer, CMake and a C++17 compiler:

```bash
git clone https://github.com/jiscop85/sim-to-real-digital-twin
cd sim-to-real-digital-twin
pip install -e .
python -m twin build      # compiles the C++ core against the MuJoCo from pip
python -m twin view       # watch the robot walk
python -m twin dry-run    # the control loop in real time, with the simulator in place of the robot
python -m twin bench      # repeat the motor results (downloads 58 MB of recordings)
```

On Windows, use WSL, or open the repository in a GitHub Codespace (`Code`, then `Codespaces`), which needs no installation. `view` needs a screen.

## The motor twin

Simulators usually treat a servo as a spring and a damper. A real one sticks, loses torque in its gears, reacts late, and gets weaker as it warms up. The twin contains these effects:

- the control loop of the servo firmware, with its deadband and voltage limit,
- a DC motor whose constants change with temperature,
- dry friction that grows with the load on the gears,
- in a second version, a small network in place of the friction formula.

Both versions were identified in [ai-for-physics](https://github.com/jiscop85/jiscop85/tree/main/ai-for-physics) from public recordings of a servo that swings a pendulum. Here they run in C++ and reproduce the numbers of the original JAX code. The recordings with one controller gain were never used for fitting. All results below come from these 137 recordings.

<img src="docs/motor.png" width="100%" alt="Left: mean angle error for three joints, spring and damper 26 to 30 milliradians, both twins 11 to 14. Right: estimated against mounted payload.">

### The live part

While the servo moves, an unscented Kalman filter runs the twin next to it. It sees the commands and the measured angle, and it estimates the mass on the arm, together with its own uncertainty.

| Method, 119 held-out recordings with an arm of 10 cm or more | Mean error | 90 % are below |
| --- | ---: | ---: |
| Twin with network | **6.7 g** | 15 g |
| Twin | 8.5 g | 18 g |
| Twin with network, temperature unknown | 10.6 g | 21 g |
| Torque balance without friction, from the measured duty cycle | 32.7 g | 92 g |
| The same filter with a spring and damper | 37.3 g | 115 g |
| Always answering the middle value | 71.7 g | |

The estimate needs about two seconds: the mean error is 47 g after 0.5 s, 22 g after 1 s and 10 g after 2 s. The filter is slightly too confident, with 89 % of the errors within two standard deviations instead of 95 %.

## From one simulator to another world

The robot has four legs, weighs 1.5 kg and carries twelve of these servos. Its controller is a trot with 20 parameters that uses the inertial sensor to stay upright and on course. CMA-ES finds the parameters. The question is which simulator prepares it best for a place it does not know.

Four kinds of training, five repetitions each:

- **Servo:** either a spring and damper, fitted to the same recordings, or the twin.
- **World:** either always the same, or varied in payload, ground friction, slope, delays, sensor noise, voltage, motor strength and pushes.

Every controller then walks 600 times in 200 unseen worlds. There, the servos are the network models, which no training has used, and the conditions are harder than in training. A walk counts if the robot does not fall and stays within 0.05 m/s of the commanded speed.

<img src="docs/transfer.png" width="100%" alt="Share of good walks for four kinds of training. In unseen worlds: 21, 29, 29 and 55 percent.">

- **At home, everything looks perfect.** Three of the four reach 100 % in their own simulator. This says nothing about the transfer.
- **If only the servos change**, training with the twin keeps 87 %, training with the spring and damper 56 %.
- **In the unseen worlds, both parts are needed.** The twin alone is not robust: 14 % of its walks end in a fall. Variation alone keeps the robot on its feet but at the wrong speed. Together they reach 55 %. The advantage over variation alone is 26 points (exact permutation test over the five trainings, one-sided p = 0.016). With five trainings, the smaller differences are not certain.
- **The servos cause most of the loss that remains.** The best variant reaches 97 % in new worlds of the training kind. Harder conditions reduce this to 93 %, other servos to 62 %.

The last point is the main lesson: two models that differ by only 1.4 mrad on the test bench still make a clear difference to a walking robot.

## Towards hardware

The controller knows nothing about MuJoCo. It talks to a small interface with three functions: read the sensors, write the goals, switch the motors on or off. The simulator implements it here, and a servo driver would implement the same three.

Every command passes a safety filter first. It limits angles and speed of change, starts from the measured pose, and switches the motors off if the robot tilts too far, a motor gets too hot, the sensors fall silent or a value is not a number. A fault stays until somebody resets it on purpose. `dry-run` runs this complete loop in real time.

Before a first test on a real robot, these steps are still missing: a servo driver, an identification of the servos in that very robot, and tests on a stand with the feet in the air.

## Limits

- The unseen worlds are also a simulation. They show how sensitive a controller is, not how a real robot would walk.
- The network servos of the test were fitted to the same recordings as the twin, so the test is somewhat closer to the twin than reality would be. On the robot, the loads also change faster than on the bench, where neither model has been checked.
- The payloads of the held-out recordings also appear in the training recordings, with other controller gains. The estimator does not know them, but the motor models have been fitted to such loads.
- Near the largest load that the servo can lift (0.41 to 0.44 Nm), the twin becomes unreliable. Its worst recording is off by 95 mrad, that of the network version by 58 mrad.
- The controller does not measure its speed, so a heavy payload slows it down.

## How it is built

| Folder | Content |
| --- | --- |
| `core/` | C++17: servo, estimator, controller, safety filter, robot in MuJoCo, real-time loop, tests |
| `twin/` | Python: data, experiments, robot model, command line |
| `models/` | Identified servo models and the robot |
| `results/` | Every number and every trained controller of this page |
| `tools/` | Figures, film, samples, import of the models |

```bash
pip install -e .[dev]
python -m twin build --tests
ctest --test-dir build        # C++
python -m pytest              # Python
python -m twin train          # train all 20 controllers again, about 75 minutes on two cores
python -m twin transfer       # and test them, about 25 minutes
```

`train` continues where `results/policies.json` ends, so delete this file to start from zero. The continuous integration repeats the motor results on all held-out recordings and compares them with the published ones.

## Who did what

A project by **Arash Javadifar**, built together with **Claude** (Anthropic).

- Arash: idea, goals and priorities, decisions, owner and maintainer.
- Claude: design of the method, code, tests, experiments and text, written on his instructions.

Every commit names both.

## Licence

MIT, see [LICENSE](LICENSE). The recordings are Apache 2.0. Sources and licences of all foreign work are in [THIRD_PARTY.md](THIRD_PARTY.md).
