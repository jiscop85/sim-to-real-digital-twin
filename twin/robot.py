"""The quadruped as a MuJoCo model. `python -m twin.robot` writes models/quadruped.xml.

A robot of our own, sized for the servos of the recordings: 1.5 kg, standing 13 cm high. It does not exist as hardware.
"""

from __future__ import annotations

from pathlib import Path

HIP_X, HIP_Y, SIDE, THIGH, SHANK, FOOT = 0.095, 0.045, 0.035, 0.08, 0.08, 0.012
TRUNK, ABDUCTION, UPPER, LOWER = 0.78, 0.065, 0.085, 0.03  # kg
LEGS = ("fl", "fr", "rl", "rr")
STAND = (0.0, 0.62, -1.24)  # rad


def leg(name: str) -> str:
    x = HIP_X if name[0] == "f" else -HIP_X
    s = 1 if name[1] == "l" else -1
    return f"""
      <body name="{name}_abduction" pos="{x} {s * HIP_Y} 0">
        <joint name="{name}_abduction" axis="1 0 0" range="-0.8 0.8"/>
        <inertial pos="0 {s * 0.012:.3f} 0" mass="{ABDUCTION}" diaginertia="1.6e-5 1.6e-5 1.6e-5"/>
        <geom class="look" type="box" size="0.017 0.014 0.0125" pos="0 {s * 0.004:.3f} 0" material="graphite"/>
        <geom class="look" type="cylinder" fromto="0 {s * 0.016:.3f} 0 0 {s * 0.026:.3f} 0" size="0.0145" material="cyan"/>
        <body name="{name}_thigh" pos="0 {s * SIDE} 0">
          <joint name="{name}_hip" axis="0 1 0" range="-0.6 2.1"/>
          <inertial pos="0 0 -0.022" mass="{UPPER}" diaginertia="5.5e-5 5.5e-5 1.2e-5"/>
          <geom class="look" type="cylinder" fromto="0 {-s * 0.008:.3f} 0 0 {s * 0.008:.3f} 0" size="0.0155" material="graphite"/>
          <geom class="look" type="capsule" fromto="0 0 -0.008 0 0 {-THIGH + 0.008:.3f}" size="0.0085" material="white"/>
          <geom class="look" type="cylinder" fromto="0 -0.009 {-THIGH} 0 0.009 {-THIGH}" size="0.0115" material="graphite"/>
          <body name="{name}_shank" pos="0 0 {-THIGH}">
            <joint name="{name}_knee" axis="0 1 0" range="-2.7 -0.15"/>
            <inertial pos="0 0 -0.035" mass="{LOWER}" diaginertia="1.8e-5 1.8e-5 2e-6"/>
            <geom class="look" type="capsule" fromto="0 0 -0.006 0 0 {-SHANK + 0.010:.3f}" size="0.0062" material="white"/>
            <geom name="{name}_foot" type="sphere" size="{FOOT}" pos="0 0 {-SHANK}" material="rubber" condim="4"/>
          </body>
        </body>
      </body>"""


def xml() -> str:
    legs = "".join(leg(n) for n in LEGS)
    stand = " ".join(str(v) for _ in LEGS for v in STAND)
    return f"""<!-- Written by twin/robot.py -->
<mujoco model="quadruped">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="pyramidal" iterations="30" ls_iterations="20"/>
  <statistic extent="1" center="0 0 0.1"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="32"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.32 0.34 0.38" diffuse="0.22 0.22 0.24" specular="0.1 0.1 0.1"/>
    <rgba haze="0.043 0.102 0.188 1"/>
    <map fogstart="4" fogend="11" shadowclip="0.45" znear="0.05" zfar="12"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.10 0.19 0.32" rgb2="0.03 0.07 0.13" width="256" height="256"/>
    <texture name="tiles" type="2d" builtin="checker" rgb1="0.105 0.165 0.255" rgb2="0.085 0.140 0.222" mark="edge" markrgb="0.20 0.30 0.43" width="512" height="512"/>
    <material name="floor" texture="tiles" texrepeat="5 5" texuniform="true" reflectance="0.12" specular="0.2" shininess="0.3"/>
    <material name="white" rgba="0.90 0.93 0.97 1" specular="0.5" shininess="0.6"/>
    <material name="graphite" rgba="0.17 0.21 0.28 1" specular="0.6" shininess="0.7"/>
    <material name="cyan" rgba="0.18 0.84 0.93 1" specular="0.6" shininess="0.7" emission="0.25"/>
    <material name="rubber" rgba="0.07 0.08 0.10 1" specular="0.1" shininess="0.1"/>
  </asset>
  <default>
    <joint type="hinge" damping="0" armature="0.00045"/>
    <geom solref="0.008 1" friction="0.8 0.005 0.0001"/>
    <default class="look"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
  </default>
  <worldbody>
    <light name="rim" pos="-2 2 1.5" dir="0.6 -0.6 -0.5" directional="true" diffuse="0.10 0.26 0.34" castshadow="false"/>
    <geom name="ground" type="plane" size="0 0 0.05" material="floor" condim="4"/>
    <body name="trunk" pos="0 0 {THIGH + SHANK}">
      <freejoint/>
      <light name="key" mode="track" pos="0.12 -0.16 1.2" dir="-0.1 0.133 -1" directional="true" diffuse="0.75 0.76 0.8" specular="0.3 0.3 0.3" castshadow="true"/>
      <inertial pos="0 0 0" mass="{TRUNK}" diaginertia="1.2e-3 3.4e-3 4.1e-3"/>
      <geom name="trunk" type="box" size="0.11 0.034 0.022" material="white"/>
      <geom class="look" type="box" size="0.085 0.030 0.006" pos="0 0 0.026" material="graphite"/>
      <geom class="look" type="box" size="0.012 0.028 0.017" pos="0.113 0 0.004" material="graphite"/>
      <geom class="look" type="sphere" size="0.006" pos="0.125 0.013 0.007" material="cyan"/>
      <geom class="look" type="sphere" size="0.006" pos="0.125 -0.013 0.007" material="cyan"/>
      <geom class="look" type="box" size="0.06 0.0346 0.003" pos="0 0 -0.008" material="cyan"/>{legs}
    </body>
  </worldbody>
  <keyframe>
    <key name="stand" qpos="0 0 {THIGH * 0.8139 * 2 + FOOT + 0.001:.4f} 1 0 0 0 {stand}"/>
  </keyframe>
</mujoco>
"""


if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "models/quadruped.xml"
    path.write_text(xml(), encoding="utf-8")
    print(path)
