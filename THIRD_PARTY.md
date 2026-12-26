# Work of others in this project

| What | From | Licence |
| --- | --- | --- |
| `samples/recordings.npz`: six recordings of an MD300 servo, shortened to the columns that are used here | [MangDang BAM data](https://github.com/mangdangroboticsclub/bam), release `md300-data-v1` | Apache 2.0, text in `samples/LICENSE` |
| The full set of 489 recordings, downloaded on demand and not stored here | the same release | Apache 2.0 |
| Equations of the servo with friction models M1 to M6 | Duclusaud, Passault, Padois, Ly: *Extended friction models for the physics simulation of servo actuators*, 2024, [arXiv:2410.08650](https://arxiv.org/abs/2410.08650) | own implementation |
| `models/motors.json`: parameters and network weights fitted to those recordings | [ai-for-physics](https://github.com/jiscop85/ai-for-physics), and `tools/fit_plain_servo.py` | MIT |
| Physics of the robot | [MuJoCo](https://github.com/google-deepmind/mujoco), installed with pip | Apache 2.0 |
| CMA-ES | [pycma](https://github.com/CMA-ES/pycma), installed with pip | BSD 3-Clause |
