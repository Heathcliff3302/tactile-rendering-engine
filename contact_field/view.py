"""Display camera depth and contact footprints in real time."""

from __future__ import annotations

from tre_config import param

import argparse

import mujoco

from world.view import add_view_args, run_viewer

from .field import ContactFieldEngine
from .objects import HalfSpace
from .run import default_grid
from .viz import add_contact_dots, depth_image, on_surface

DEPTH_SCALE_M = param("geometry.view.depth_scale_m")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_view_args(parser)
    parser.add_argument("--binning", type=int, default=param("geometry.grid.binning"))
    args = parser.parse_args(argv)
    grid = default_grid(args.binning)
    engine = ContactFieldEngine(grid, HalfSpace())
    H, W = grid.shape

    def on_frame(viewer, world, program, t_sim):
        import time
        start = time.perf_counter()
        R, t = world.R, world.data.mocap_pos[world.mocap_id].copy()
        f = engine.compute(R, t)
        ms = (time.perf_counter() - start) * 1e3
        viewer.user_scn.ngeom = 0
        flat = f.mask.ravel()
        if f.n_contact:
            pts = grid.points_m.reshape(-1, 3)[flat] @ R.T + t
            add_contact_dots(viewer.user_scn, on_surface(pts, engine.obj), f.depth_m.ravel()[flat], DEPTH_SCALE_M)
        images = []
        viewport = viewer.viewport
        if viewport is not None and viewport.width > 0:
            w = viewport.width // 4
            h = int(w * H / W)
            img = depth_image(f.depth_m, grid.valid, DEPTH_SCALE_M, (h, w))
            images.append((mujoco.MjrRect(viewport.width - w, viewport.height - h, w, h), img))
        labels = "\n\nlayer 2\ncontact area\nfootprint\nmax depth\ncontact pixels\nview edge\ncompute"
        values = (f"\n\n\n{f.area_m2 * 1e6:.2f} mm2\n{f.footprint_m2 * 1e6:.2f} mm2\n{f.max_depth_m * 1e3:.3f} mm\n"
                  f"{f.n_contact}\n{'yes (area is a lower bound)' if f.touches_view_edge else 'no'}\n{ms:.2f} ms")
        return labels, values, images

    return run_viewer(args, on_frame, ("\n\ntop right", "\n\ncamera-view depth image"))


if __name__ == "__main__":
    raise SystemExit(main())
