"""Draws docs/demo.webp: on the left a real recording of the servo, on the right the simulated robot.

    MUJOCO_GL=egl python tools/film.py [--stills]
"""

import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import cairocffi as cairo
import mujoco
import numpy as np

from twin import core, data, transfer

W, H, SPLIT, FPS = 1200, 600, 500, 20
SECONDS = 6.0
NIGHT, PANEL, LINE = (0.035, 0.075, 0.133), (0.050, 0.104, 0.178), (0.16, 0.25, 0.37)
INK, SOFT = (0.93, 0.96, 0.99), (0.60, 0.69, 0.80)
CYAN, AMBER = (0.18, 0.84, 0.93), (1.0, 0.74, 0.30)


def text(c, x, y, s, size=17, color=INK, weight="", align=0.0):
    c.select_font_face("Inter" + weight)
    c.set_font_size(size)
    c.set_source_rgb(*color)
    c.move_to(x - align * c.text_extents(s)[4], y)
    c.show_text(s)
    c.new_path()


def line(c, points, color, width=2.0, dash=(), alpha=1.0):
    c.set_source_rgba(*color, alpha)
    c.set_line_width(width)
    c.set_dash(dash)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    for i, p in enumerate(points):
        (c.line_to if i else c.move_to)(*p)
    c.stroke()
    c.set_dash([])


def pendulum(c, x, y, angle, color, alpha, width, radius):
    reach = 122
    tip = (x + reach * np.sin(angle), y + reach * np.cos(angle))
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    line(c, [(x, y), tip], color, width, alpha=alpha)
    c.arc(*tip, radius, 0, 7)
    c.set_source_rgba(*color, alpha)
    c.fill()


class Chart:
    def __init__(self, x, y, w, h, low, high):
        self.box, self.low, self.high = (x, y, w, h), low, high

    def at(self, t, v):
        x, y, w, h = self.box
        return x + w * t / SECONDS, y + h * (1 - (v - self.low) / (self.high - self.low))

    def grid(self, c, ticks, form):
        x, _, w, _ = self.box
        for v in ticks:
            y = self.at(0, v)[1]
            line(c, [(x, y), (x + w, y)], LINE, 1)
            text(c, x - 10, y + 5, form(v), 13, SOFT, align=1)


def bench_panel(c, k, log, twin, estimate):
    t = np.arange(len(log["q"])) * 0.005
    text(c, 34, 48, "Real servo, recorded", 23, weight=" SemiBold")
    text(c, 34, 74, "The twin gets the commands only", 15.5, SOFT)
    x, y = 118, 130
    c.rectangle(x - 26, y - 22, 52, 44)
    c.set_source_rgb(*LINE)
    c.fill()
    pendulum(c, x, y, twin[k], CYAN, 0.9, 9, 19)
    pendulum(c, x, y, log["q"][k], INK, 1, 3, 10)
    c.arc(x, y, 7, 0, 7)
    c.set_source_rgb(*SOFT)
    c.fill()
    text(c, 262, 128, "measured", 15.5)
    c.arc(246, 123, 5, 0, 7)
    c.set_source_rgb(*INK)
    c.fill()
    text(c, 262, 154, "digital twin", 15.5)
    c.arc(246, 149, 5, 0, 7)
    c.set_source_rgb(*CYAN)
    c.fill()
    miss = np.degrees(np.mean(np.abs(twin - log["q"])[: k + 1]))
    text(c, 240, 214, f"{miss:.1f}°", 38, weight=" SemiBold")
    text(c, 240, 238, "mean difference so far", 14, SOFT)

    degrees = np.degrees(log["q"]), np.degrees(twin)
    low, high = min(map(np.min, degrees)) - 4, max(map(np.max, degrees)) + 4
    chart = Chart(84, 306, 384, 96, low, high)
    text(c, 34, 290, "Angle", 14.5, SOFT)
    ticks = [v for v in range(-90, 91, 30) if low < v < high]
    chart.grid(c, ticks, lambda v: f"{v}°")
    step = slice(0, k + 1, 4)
    line(c, [chart.at(*p) for p in zip(t[step], degrees[1][step])], CYAN, 4.5, alpha=0.9)
    line(c, [chart.at(*p) for p in zip(t[step], degrees[0][step])], INK, 1.7)

    grams, sigma = 1e3 * estimate["mass"], 1e3 * estimate["sigma"]
    chart = Chart(84, 458, 384, 96, 0, 330)
    text(c, 34, 440, "Payload, estimated from the movement", 14.5, SOFT)
    text(c, 468, 440, f"{grams[k]:.0f} g", 19, AMBER, " SemiBold", 1)
    chart.grid(c, (0, 100, 200, 300), lambda v: f"{v:.0f} g")
    band = [chart.at(a, min(330, b)) for a, b in zip(t[step], (grams + 2 * sigma)[step])]
    band += [chart.at(a, max(0, b)) for a, b in zip(t[step][::-1], (grams - 2 * sigma)[step][::-1])]
    for i, p in enumerate(band):
        (c.line_to if i else c.move_to)(*p)
    c.set_source_rgba(*AMBER, 0.22)
    c.fill()
    true = 1e3 * log["mass"]
    line(c, [chart.at(0, true), chart.at(SECONDS, true)], INK, 1.4, (5, 5), 0.8)
    line(c, [chart.at(*p) for p in zip(t[step], grams[step])], AMBER, 2.6)
    text(c, 34, 582, f"Dashed: the {true:.0f} g that were really mounted", 13.5, SOFT)


def robot_panel(c, picture, speed, wanted):
    surface = cairo.ImageSurface.create_for_data(bytearray(picture.tobytes()), cairo.FORMAT_RGB24, W - SPLIT, H, 4 * (W - SPLIT))
    c.set_source_surface(surface, SPLIT, 0)
    c.paint()
    fade = cairo.LinearGradient(0, 0, 0, 120)
    fade.add_color_stop_rgba(0, *NIGHT, 0.9)
    fade.add_color_stop_rgba(1, *NIGHT, 0)
    c.set_source(fade)
    c.rectangle(SPLIT, 0, W - SPLIT, 120)
    c.fill()
    text(c, SPLIT + 34, 48, "Robot in simulation, with the twins of these servos", 23, weight=" SemiBold")
    text(c, SPLIT + 34, 74, "In a world that training did not contain", 15.5, SOFT)
    text(c, SPLIT + 34, H - 46, f"{speed:.2f} m/s", 34, weight=" SemiBold")
    text(c, SPLIT + 34, H - 22, f"commanded {wanted:.2f} m/s", 15, SOFT)


def render(poses, chosen):
    model = mujoco.MjModel.from_xml_path(str(core.ROOT / "models/quadruped.xml"))
    d, camera = mujoco.MjData(model), mujoco.MjvCamera()
    kernel = np.ones(41) / 41
    path = np.stack([np.convolve(np.pad(poses[:, a], 20, "edge"), kernel, "valid") for a in (0, 1)], 1)
    out = []
    with mujoco.Renderer(model, H, W - SPLIT) as r:
        for i in chosen:
            d.qpos[:] = poses[i]
            mujoco.mj_forward(model, d)
            camera.lookat[:] = path[i, 0], path[i, 1], 0.085
            camera.distance, camera.azimuth, camera.elevation = 0.8, 130 + 0.06 * i, -16
            r.update_scene(d, camera)
            rgb = r.render()
            out.append(np.dstack([rgb[..., ::-1], np.full(rgb.shape[:2], 255, np.uint8)]))
    return out


def main(stills=False):
    log = next(s for s in data.samples() if s["kind"] == "gait_knee")
    servo = core.servo(log["output"], "network")
    twin, estimate = servo.replay(log), servo.estimate(log)
    wanted = 0.3
    result, poses = core.Robot(servos=transfer.servos()).walk(
        transfer.chosen(), transfer.unseen(np.random.default_rng(11)), [wanted, 0], SECONDS + 2, film=True)
    poses = poses[0][100:]  # without the first two seconds, in which it stands up and starts
    frames = range(int(SECONDS * FPS))
    if stills:
        frames = [30, 110]
    when = [i / FPS for i in frames]
    pictures = render(poses, [min(round(t * 50), len(poses) - 1) for t in when])
    folder = core.ROOT / "output/film"
    folder.mkdir(parents=True, exist_ok=True)
    for i, (t, picture) in enumerate(zip(when, pictures)):
        surface = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        c = cairo.Context(surface)
        c.set_source_rgb(*PANEL)
        c.paint()
        k = min(round(t * 200), len(twin) - 1)
        bench_panel(c, k, log, twin, estimate)
        now = min(round(t * 50), len(poses) - 1)
        before = max(0, now - 50)
        speed = (poses[now, 0] - poses[before, 0]) / max(0.02 * (now - before), 0.02) if now > 25 else result["speed"][0]
        robot_panel(c, picture, speed, wanted)
        surface.write_to_png(str(folder / f"{i:04d}.png"))
    if not stills:
        target = core.ROOT / "docs/demo.webp"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(folder / "%04d.png"), "-c:v", "libwebp_anim",
                        "-quality", "78", "-compression_level", "5", "-loop", "0", str(target)], check=True)
        print(target, target.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main("--stills" in sys.argv)
