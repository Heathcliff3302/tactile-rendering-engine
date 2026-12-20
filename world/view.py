"""Interactive contact viewer with configurable motion increments and camera pose."""

from __future__ import annotations

from tre_config import param

import argparse
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

from .run import PressWorld
from .scenarios import PressProgram, PressScenario
from .trajectory import PHASES, duration_s, gap_at

KEY_UP, KEY_DOWN, KEY_RIGHT, KEY_LEFT, KEY_SPACE, KEY_BACKSPACE = 265, 264, 262, 263, 32, 259
DEPTH_STEP_M, ANGLE_STEP_DEG = tuple(param("geometry.view.step_m_deg"))


class LiveState:
    def __init__(self, angle_deg: float, depth_m: float, rate_mps: float):
        self.angle_deg, self.depth_m, self.rate_mps = angle_deg, depth_m, rate_mps
        self.paused = False
        self.restart = True
        self.lock = threading.Lock()

    def on_key(self, key: int) -> None:
        with self.lock:
            if key == KEY_UP:
                self.depth_m = min(param("geometry.scenarios.max_depth_m"), self.depth_m + DEPTH_STEP_M)
            elif key == KEY_DOWN:
                self.depth_m = max(DEPTH_STEP_M, self.depth_m - DEPTH_STEP_M)
            elif key == KEY_RIGHT:
                self.angle_deg = min(param("geometry.scenarios.max_abs_angle_deg"), self.angle_deg + ANGLE_STEP_DEG)
            elif key == KEY_LEFT:
                self.angle_deg = max(-param("geometry.scenarios.max_abs_angle_deg"), self.angle_deg - ANGLE_STEP_DEG)
            elif key == KEY_SPACE:
                self.paused = not self.paused
                return
            elif key != KEY_BACKSPACE:
                return
            self.restart = True


def gap_figure(program: PressProgram, t_now: float) -> mujoco.MjvFigure:
    """Commanded gap over the program, with a cursor at the current time."""
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = "commanded gap (mm)"
    fig.xlabel = "time (s)"
    fig.flg_extend = 1
    fig.figurergba[3] = param("geometry.view.alpha")
    t = np.linspace(0.0, duration_s(program), param("geometry.view.curve_samples"))
    gap, _ = gap_at(program, t)
    fig.linepnt[0] = len(t)
    fig.linedata[0][: 2 * len(t)] = np.column_stack([t, gap * 1e3]).ravel()
    fig.linepnt[1] = 2
    fig.linedata[1][:4] = [t_now, gap.min() * 1e3, t_now, gap.max() * 1e3]
    fig.linergb[1] = tuple(param("geometry.view.cursor_rgb"))
    return fig


def add_view_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--angle", type=float, default=param("geometry.controls.angle_deg"))
    parser.add_argument("--depth", type=float, default=param("geometry.controls.depth_mm"), help="mm")
    parser.add_argument("--rate", type=float, default=param("geometry.controls.rate_mm_s"), help="mm/s")
    parser.add_argument("--panels", action="store_true", help="show MuJoCo's side panels")


def run_viewer(args, on_frame=None, extra_help: tuple[str, str] = ("", "")) -> int:
    """The live press loop. ``on_frame(viewer, world, program, t_sim)`` is called each
    frame after the pose update, inside the viewer lock, and returns
    ``(text_labels, text_values, images)`` to append to the overlays; images are
    ``(MjrRect, rgb)`` pairs. Layer 2 uses it to add the contact field without
    layer 1 depending on layer 2."""
    state = LiveState(args.angle, args.depth * 1e-3, args.rate * 1e-3)
    world = PressWorld(PressScenario(args.angle, PressProgram(depth_m=state.depth_m, press_rate_mps=state.rate_mps)))
    model, data = world.model, world.data
    with mujoco.viewer.launch_passive(model, data, key_callback=state.on_key,
                                      show_left_ui=args.panels, show_right_ui=args.panels) as viewer:
        viewer.cam.lookat[:] = tuple(param("geometry.view.lookat_m"))
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = tuple(param("geometry.view.pose_m_deg"))
        program, t_sim, last = world.program, 0.0, time.perf_counter()
        while viewer.is_running():
            with state.lock:
                if state.restart:
                    program = PressProgram(depth_m=state.depth_m, press_rate_mps=state.rate_mps)
                    world.scenario = PressScenario(state.angle_deg, program)
                    world.set_contact_angle(state.angle_deg)
                    t_sim, state.restart = 0.0, False
                paused = state.paused
            now = time.perf_counter()
            if not paused:
                t_sim = (t_sim + now - last) % duration_s(program)
            last = now
            gap, phase = gap_at(program, np.array([t_sim]))
            labels, values, images = "", "", []

            # set_texts / set_figures / set_images are called outside it.
            with viewer.lock():
                world.set_gap(float(gap[0]))
                mujoco.mj_forward(model, data)
                rigid, shell = world.clearances(data.mocap_pos[world.mocap_id])
                if on_frame is not None:
                    labels, values, images = on_frame(viewer, world, program, t_sim)
            status = ("INVALID: fixture through plate" if rigid < 0 else
                      "warning: overlap reaches inner shell" if shell < 0 else "ok")
            viewer.set_texts([
                (None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 "contact angle\ndepth\nphase\ngap\nfixture clearance\ninner shell\nstatus" + labels,
                 f"{state.angle_deg:+.0f} deg\n{program.depth_m * 1e3:.1f} mm\n{PHASES[phase[0]]}"
                 f"{' (paused)' if paused else ''}\n{gap[0] * 1e3:+.2f} mm\n{rigid * 1e3:+.2f} mm\n"
                 f"{shell * 1e3:+.2f} mm\n{status}" + values),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 "Up/Down\nLeft/Right\nSpace\nBackspace\n0-3" + extra_help[0],
                 f"depth -/+ {DEPTH_STEP_M * 1e3:g} mm\ncontact angle -/+ {ANGLE_STEP_DEG:g} deg\npause\nrestart\ntoggle parts" + extra_help[1]),
            ])
            viewport = viewer.viewport
            if viewport is not None and viewport.width > 0:
                w, h = viewport.width // 3, viewport.height // 4
                viewer.set_figures((mujoco.MjrRect(viewport.width - w, 0, w, h), gap_figure(program, t_sim)))
                if images:
                    viewer.set_images(images)
            viewer.sync()

            time.sleep(max(0.0, 1.0 / param("geometry.view.refresh_hz") - (time.perf_counter() - now)))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_view_args(parser)
    return run_viewer(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
