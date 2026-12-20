"""Render contact depth, projected footprints and geometry histories."""

from __future__ import annotations

from tre_config import param

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from world.run import OUT_ROOT, add_scenario_args, scenario_from_args
from world.scenarios import classic_matrix
from world.trajectory import PHASES

from .run import default_grid, quat_to_matrix, run_scenario
from .objects import HalfSpace
from .viz import add_contact_dots, depth_image, on_surface

VIEW_W, VIEW_H, PANEL_W, STRIP_H, FPS = param("geometry.display.field_size_px_fps")
DEPTH_SCALE_M = param("geometry.view.depth_scale_m")


def _curves(world_record, field, t_now: float, width: int) -> Image.Image:
    img = Image.new("RGB", (width, STRIP_H), tuple(param("geometry.display.background_rgb")))
    draw = ImageDraw.Draw(img)
    t = world_record.t_s
    pad, half = 12, width // 2

    def plot(x0, x1, y, colour, lo, hi, label):
        xs = x0 + (t - t[0]) / (t[-1] - t[0]) * (x1 - x0)
        ys = pad + (hi - y) / max(hi - lo, 1e-12) * (STRIP_H - 2 * pad)
        draw.line(list(zip(xs, ys)), fill=colour, width=2)
        xn = x0 + (t_now - t[0]) / (t[-1] - t[0]) * (x1 - x0)
        draw.line([(xn, pad), (xn, STRIP_H - pad)], fill=tuple(param("geometry.display.cursor_rgb")), width=1)
        draw.text((x0, 0), label, fill=tuple(param("geometry.display.label_rgb")))

    gap = world_record.commanded_gap_m * 1e3
    plot(pad, half - pad, gap, tuple(param("geometry.display.curve_rgb")), min(gap.min(), -param("geometry.display.min_gap_extent_mm")), gap.max(), "layer 1: commanded gap (mm)")
    area = field.area_m2 * 1e6
    plot(half + pad, width - pad, area, tuple(param("geometry.display.area_rgb")), 0.0, max(area.max(), param("geometry.display.min_area_extent_mm2")),
         f"layer 2: contact area (mm2), peak {area.max():.1f}")
    return img


def render_run(world, world_record, field, out_dir: Path, *, fps: int = FPS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, data, grid = world.model, world.data, field.grid
    renderer = mujoco.Renderer(model, height=VIEW_H, width=VIEW_W)
    H, W = grid.shape
    times = np.arange(world_record.t_s[0], world_record.t_s[-1], 1.0 / fps)
    index = np.searchsorted(world_record.t_s, times).clip(0, len(world_record.t_s) - 1)
    deepest = int(np.argmax(field.max_depth_m))
    panel_h = int(PANEL_W * H / W)

    def compose(i: int) -> Image.Image:
        pos, quat = world_record.fingertip_pos_m[i], world_record.fingertip_quat_wxyz[i]
        data.mocap_pos[world.mocap_id], data.mocap_quat[world.mocap_id] = pos, quat
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="oblique")
        sel = field.frame == i
        if sel.any():
            pts = grid.points_m.reshape(-1, 3)[field.pixel[sel]] @ quat_to_matrix(quat).T + pos
            add_contact_dots(renderer.scene, on_surface(pts, HalfSpace()), field.depth_m[sel], DEPTH_SCALE_M,
                             max_dots=param("geometry.display.max_dots"))
        view = Image.fromarray(renderer.render())
        panel = Image.new("RGB", (PANEL_W, VIEW_H), tuple(param("geometry.display.panel_rgb")))
        panel.paste(Image.fromarray(depth_image(field.dense_depth(i), grid.valid, DEPTH_SCALE_M,
                                                (panel_h, PANEL_W))), (0, 40))
        d = ImageDraw.Draw(panel)
        d.text((8, 8), f"camera-view nominal depth ({W}x{H}), colour scale 0-{DEPTH_SCALE_M * 1e3:g} mm",
               fill=tuple(param("geometry.display.curve_rgb")))
        lines = [f"area {field.area_m2[i] * 1e6:7.2f} mm2   footprint {field.footprint_m2[i] * 1e6:7.2f} mm2",
                 f"max depth {field.max_depth_m[i] * 1e3:.3f} mm   pixels {field.n_contact[i]}",
                 "contact reaches view edge: area is a lower bound" if field.touches_view_edge[i] else ""]
        for k, line in enumerate(lines):
            d.text((8, 50 + panel_h + 14 * k), line, fill=tuple(param("geometry.display.area_rgb")) if k == 2 else tuple(param("geometry.display.detail_rgb")))
        top = Image.new("RGB", (VIEW_W + PANEL_W, VIEW_H))
        top.paste(view, (0, 0))
        top.paste(panel, (VIEW_W, 0))
        meta = world_record.metadata
        dd = ImageDraw.Draw(top)
        dd.text((10, 8), f"contact angle {meta['contact_angle_deg']:+g} deg  depth {world.program.depth_m * 1e3:g} mm  "
                         f"t = {world_record.t_s[i]:.2f} s  phase = {PHASES[world_record.phase[i]]}",
                fill=tuple(param("geometry.display.text_rgb")))
        dd.text((10, 22), "layer 2: geometric contact field only (no deformation); dots = contact footprint on the plate, coloured by depth",
                fill=tuple(param("geometry.display.overlay_rgb")))
        if not meta["valid"] and world_record.rigid_clearance_m[i] < 0:
            dd.text((10, 36), "INVALID (layer 1): rigid mount passes through the plate", fill=tuple(param("geometry.display.alert_rgb")))
        canvas = Image.new("RGB", (top.width, top.height + STRIP_H))
        canvas.paste(top, (0, 0))
        canvas.paste(_curves(world_record, field, world_record.t_s[i], top.width), (0, top.height))
        return canvas

    video = out_dir / "contact_field.mp4"
    with imageio.get_writer(video, fps=fps, codec="libx264", quality=7, macro_block_size=1) as writer:
        for i in index:
            writer.append_data(np.asarray(compose(int(i))))
    key = out_dir / "contact_field_deepest.png"
    compose(deepest).save(key)
    renderer.close()
    return {"video": str(video), "keyframe": str(key)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_scenario_args(parser)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--binning", type=int, default=param("geometry.grid.binning"))
    args = parser.parse_args(argv)
    grid = default_grid(args.binning)
    scenarios = classic_matrix() if args.matrix else [scenario_from_args(args)]
    tiles, fingertip = [], None
    for scenario in scenarios:
        world, world_record, field = run_scenario(scenario, grid, fingertip)
        fingertip = world.fingertip
        out = OUT_ROOT / ("matrix" if args.matrix else "") / scenario.name
        info = render_run(world, world_record, field, out)
        tiles.append(Image.open(info["keyframe"]))
        print(info["video"])
    if args.matrix:
        w, h = tiles[0].size
        tw, th = w // 3, h // 3
        cols = len(param("geometry.scenarios.depths_m"))
        sheet = Image.new("RGB", (tw * cols, th * len(param("geometry.scenarios.contact_angles_deg"))))
        for k, tile in enumerate(tiles):
            sheet.paste(tile.resize((tw, th)), ((k % cols) * tw, (k // cols) * th))
        path = OUT_ROOT / "matrix" / "contact_field_sheet.png"
        sheet.save(path)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
