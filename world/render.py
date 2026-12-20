"""Render a kinematic press as a video, keyframe or contact sheet."""

from __future__ import annotations

from tre_config import param

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .run import OUT_ROOT, PressWorld, add_scenario_args, scenario_from_args
from .scenarios import classic_matrix
from .trajectory import PHASES

VIEW_W, VIEW_H, STRIP_H = param("geometry.display.world_size_px")
FPS = param("geometry.display.fps")


def _strip(record, t_now: float, width: int) -> Image.Image:
    img = Image.new("RGB", (width, STRIP_H), tuple(param("geometry.display.background_rgb")))
    draw = ImageDraw.Draw(img)
    t, gap = record.t_s, record.commanded_gap_m * 1e3
    lo, hi = min(gap.min(), -param("geometry.display.min_gap_extent_mm")), max(gap.max(), param("geometry.display.min_gap_extent_mm"))
    pad = 12

    def xy(ti, gi):
        return (pad + (ti - t[0]) / (t[-1] - t[0]) * (width - 2 * pad),
                pad + (hi - gi) / (hi - lo) * (STRIP_H - 2 * pad))

    draw.line([xy(t[0], 0.0), xy(t[-1], 0.0)], fill=tuple(param("geometry.display.reference_rgb")), width=2)       # plate surface
    draw.line([xy(ti, gi) for ti, gi in zip(t, gap)], fill=tuple(param("geometry.display.curve_rgb")), width=2)
    x_now = xy(t_now, 0)[0]
    draw.line([(x_now, pad), (x_now, STRIP_H - pad)], fill=tuple(param("geometry.display.cursor_rgb")), width=2)
    draw.text((pad, 0), "commanded gap (mm); blue = plate surface, below = nominal overlap", fill=tuple(param("geometry.display.label_rgb")))
    return img


def render_run(world: PressWorld, record, out_dir: Path, *, fps: int = FPS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, data = world.model, world.data
    renderer = mujoco.Renderer(model, height=VIEW_H, width=VIEW_W)
    times = np.arange(record.t_s[0], record.t_s[-1], 1.0 / fps)
    index = np.searchsorted(record.t_s, times).clip(0, len(record.t_s) - 1)
    deepest = int(np.argmin(record.commanded_gap_m))
    meta = record.metadata

    def compose(i: int) -> Image.Image:
        data.mocap_pos[world.mocap_id] = record.fingertip_pos_m[i]
        data.mocap_quat[world.mocap_id] = record.fingertip_quat_wxyz[i]
        mujoco.mj_forward(model, data)
        views = []
        for camera in ("oblique", "side"):
            renderer.update_scene(data, camera=camera)
            views.append(renderer.render())
        frame = Image.fromarray(np.concatenate(views, axis=1))
        draw = ImageDraw.Draw(frame)
        lines = [
            f"contact angle {meta['contact_angle_deg']:+g} deg   depth {world.program.depth_m * 1e3:g} mm   "
            f"rate {world.program.press_rate_mps * 1e3:g} mm/s   plate fixed, fingertip rotates",
            f"t = {record.t_s[i]:.2f} s   phase = {PHASES[record.phase[i]]}   "
            f"gap = {record.commanded_gap_m[i] * 1e3:+.2f} mm   "
            f"fixture clearance {record.rigid_clearance_m[i] * 1e3:+.2f} mm   "
            f"inner shell {record.inner_shell_clearance_m[i] * 1e3:+.2f} mm",
            "layer 1 only: fingertip is kinematic, no fingertip-plate collision (one-way); yellow dot = camera centre",
        ]
        for k, line in enumerate(lines):
            draw.text((10, 8 + 14 * k), line, fill=tuple(param("geometry.display.text_rgb")))
        if record.rigid_clearance_m[i] < 0:
            draw.text((10, 52), "INVALID: rigid mount passes through the plate", fill=tuple(param("geometry.display.alert_rgb")))
        elif record.inner_shell_clearance_m[i] < 0:
            draw.text((10, 52), "WARNING: overlap reaches the inner shell (gel pressed through)", fill=tuple(param("geometry.display.warning_rgb")))
        canvas = Image.new("RGB", (frame.width, frame.height + STRIP_H))
        canvas.paste(frame, (0, 0))
        canvas.paste(_strip(record, record.t_s[i], frame.width), (0, frame.height))
        return canvas

    video = out_dir / "press.mp4"
    with imageio.get_writer(video, fps=fps, codec="libx264", quality=8, macro_block_size=1) as writer:
        for i in index:
            writer.append_data(np.asarray(compose(int(i))))
    keyframe = compose(deepest)
    renderer.close()
    key_path = out_dir / "keyframe_deepest.png"
    keyframe.save(key_path)
    return {"video": str(video), "keyframe": str(key_path), "frames": len(index)}


def render_matrix(out_dir: Path) -> Path:
    tiles, fingertip = [], None
    for scenario in classic_matrix():
        world = PressWorld(scenario, fingertip)
        fingertip = world.fingertip
        record = world.run()
        record.save(out_dir / scenario.name)
        tiles.append(Image.open(render_run(world, record, out_dir / scenario.name)["keyframe"]))
    w, h = tiles[0].size
    tw, th = w // 2, h // 2
    cols = len(param("geometry.scenarios.depths_m"))
    sheet = Image.new("RGB", (tw * cols, th * len(param("geometry.scenarios.contact_angles_deg"))))
    for k, tile in enumerate(tiles):
        sheet.paste(tile.resize((tw, th)), ((k % cols) * tw, (k // cols) * th))
    path = out_dir / "contact_sheet.png"
    sheet.save(path)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_scenario_args(parser)
    parser.add_argument("--matrix", action="store_true")
    args = parser.parse_args(argv)
    if args.matrix:
        print(render_matrix(OUT_ROOT / "matrix"))
        return 0
    scenario = scenario_from_args(args)
    world = PressWorld(scenario)
    record = world.run()
    out = OUT_ROOT / scenario.name
    record.save(out)
    print(render_run(world, record, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
