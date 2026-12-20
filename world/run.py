"""Run prescribed motion and record poses, overlap and clearances without force feedback."""

from __future__ import annotations

from tre_config import param

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .fingertip import FingertipModel, quat_from_matrix
from .scenarios import BallPressScenario, PressProgram, PressScenario
from .scene import PHYSICS_DT_S, build_mjcf
from .trajectory import PHASES, duration_s, gap_at

SCHEMA = "tre-world-state/v2"
OUT_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "world"


@dataclass
class WorldRecord:
    metadata: dict
    t_s: np.ndarray
    phase: np.ndarray
    commanded_gap_m: np.ndarray
    fingertip_pos_m: np.ndarray
    fingertip_quat_wxyz: np.ndarray
    fingertip_vel_mps: np.ndarray
    rigid_clearance_m: np.ndarray
    inner_shell_clearance_m: np.ndarray

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "world.json").write_text(json.dumps(self.metadata, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
        np.savez_compressed(directory / "world.npz", **{
            k: getattr(self, k) for k in ("t_s", "phase", "commanded_gap_m", "fingertip_pos_m",
                                          "fingertip_quat_wxyz", "fingertip_vel_mps",
                                          "rigid_clearance_m", "inner_shell_clearance_m")})
        return directory


class PressWorld:
    """One plate, one fingertip, one press program, on MuJoCo's fixed timestep.

    The model is built once; ``set_contact_angle`` only changes the fingertip pose,
    so the interactive viewer can change the angle without rebuilding.
    """

    def __init__(self, scenario: PressScenario = PressScenario(), fingertip: FingertipModel | None = None):
        self.fingertip = fingertip or FingertipModel()
        self.scenario = scenario
        self.xml = build_mjcf(self.fingertip, scenario.plate)
        self.model = mujoco.MjModel.from_xml_string(self.xml, assets=self.fingertip.mj_assets())
        self.data = mujoco.MjData(self.model)
        self.mocap_id = self.model.body("fingertip").mocapid[0]
        self.normal = scenario.plate.normal_world
        self._gel = self.fingertip.vertices_m("gel")
        self._rigid = self.fingertip.vertices_m("rigid")
        self._shell = self.fingertip.vertices_m("inner_shell")
        self.set_contact_angle(scenario.contact_angle_deg)

    @property
    def program(self) -> PressProgram:
        return self.scenario.program

    def set_contact_angle(self, angle_deg: float) -> None:
        self.contact_angle_deg = float(angle_deg)
        self.R = self.fingertip.rotation(angle_deg)
        self.quat = quat_from_matrix(self.R)
        heights = self._gel @ self.R.T @ self.normal
        self.support_body = self._gel[int(np.argmin(heights))]     # gel point that meets the plate first
        # Body origin at zero gap: the support point sits on the plate, at the world origin.
        self.contact_origin = -(self.R @ self.support_body)

    def body_position(self, gap_m: float) -> np.ndarray:
        return self.contact_origin + self.normal * gap_m

    def clearances(self, body_pos: np.ndarray) -> tuple[float, float]:
        """Signed distance of the rigid parts and of the inner shell to the plate."""
        rigid = float(np.min((self._rigid @ self.R.T + body_pos) @ self.normal))
        shell = float(np.min((self._shell @ self.R.T + body_pos) @ self.normal))
        return rigid, shell

    def set_gap(self, gap_m: float) -> None:
        self.data.mocap_pos[self.mocap_id] = self.body_position(gap_m)
        self.data.mocap_quat[self.mocap_id] = self.quat

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.set_gap(self.program.clearance_m)
        mujoco.mj_forward(self.model, self.data)

    def run(self, record_hz: float = param("geometry.camera_clock.record_hz")) -> WorldRecord:
        n_steps = int(np.ceil(duration_s(self.program) / PHYSICS_DT_S))
        every = max(1, int(round(1.0 / (record_hz * PHYSICS_DT_S))))
        self.reset()
        body = self.model.body("fingertip").id
        rows = {k: [] for k in ("t", "phase", "gap", "pos", "quat", "rigid", "shell")}
        for step in range(1, n_steps + 1):
            t = step * PHYSICS_DT_S
            gap, phase = gap_at(self.program, np.array([t]))
            self.set_gap(float(gap[0]))
            mujoco.mj_step(self.model, self.data)
            if step % every == 0:
                pos = self.data.xpos[body].copy()
                rigid, shell = self.clearances(pos)
                for key, value in (("t", t), ("phase", int(phase[0])), ("gap", float(gap[0])), ("pos", pos),
                                   ("quat", self.data.xquat[body].copy()), ("rigid", rigid), ("shell", shell)):
                    rows[key].append(value)
        t_s = np.asarray(rows["t"])
        pos = np.asarray(rows["pos"])
        # The commanded trajectory is piecewise linear. At a corner, a central
        # difference mixes two phases and predicts the wrong time to contact.
        from .trajectory import program_rate
        vel = program_rate(self.program, t_s)[0][:, None] * self.normal
        rigid, shell = np.asarray(rows["rigid"]), np.asarray(rows["shell"])
        interference = bool(np.any(rigid < 0.0))
        bottom_out = bool(np.any(shell < 0.0))
        metadata = {
            "schema": SCHEMA,
            "layer": 1,
            "engine": {"name": "mujoco", "version": mujoco.__version__, "physics_dt_s": PHYSICS_DT_S},
            "force_feedback_to_layer1": False,
            "fingertip_pair_collision": "disabled: one-way coupling",
            "pose_convention": "plate fixed (world z = 0, normal +z); fingertip rotates",
            "record_hz": 1.0 / (every * PHYSICS_DT_S),
            "phases": list(PHASES),
            "scenario": self.scenario.to_dict(),
            "contact_angle_deg": self.contact_angle_deg,
            "fingertip": self.fingertip.to_dict(), "fingertip_variant": self.fingertip.variant.ref(),
            "gel_support_point_body_m": self.support_body.tolist(),
            "gap_definition": "signed distance from the undeformed gel's support point to the plate "
                              "along the plate normal; negative = nominal overlap",
            "frames": len(t_s),
            "rigid_min_clearance_m": float(rigid.min()),
            "inner_shell_min_clearance_m": float(shell.min()),
            "fixture_interference": interference,
            "gel_bottom_out": bottom_out,
            "valid": not interference,
            "warnings": (["nominal overlap reaches the inner shell: the gel is pressed through its "
                          "thickness here"] if bottom_out else []),
            "invalid_reason": ("the rigid mount passes through the plate; "
                               "reduce depth or contact angle" if interference else ""),
        }
        return WorldRecord(metadata, t_s, np.asarray(rows["phase"], dtype=np.int16), np.asarray(rows["gap"]),
                           pos, np.asarray(rows["quat"]), vel, rigid, shell)


def scenario_from_args(args) -> PressScenario:
    return PressScenario(args.angle, PressProgram(depth_m=args.depth * 1e-3, press_rate_mps=args.rate * 1e-3))


def add_scenario_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--angle", type=float, default=param("geometry.controls.angle_deg"), help="contact angle, degrees (+ = tip towards plate)")
    parser.add_argument("--depth", type=float, default=param("geometry.controls.depth_mm"), help="nominal press depth, mm")
    parser.add_argument("--rate", type=float, default=param("geometry.controls.rate_mm_s"), help="press rate, mm/s")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_scenario_args(parser)
    parser.add_argument("--record-hz", type=float, default=param("geometry.camera_clock.record_hz"))
    args = parser.parse_args(argv)
    scenario = scenario_from_args(args)
    record = PressWorld(scenario).run(record_hz=args.record_hz)
    out = record.save(OUT_ROOT / scenario.name)
    m = record.metadata
    print(json.dumps({"frames": m["frames"], "valid": m["valid"], "warnings": m["warnings"],
                      "rigid_min_clearance_mm": round(m["rigid_min_clearance_m"] * 1e3, 3),
                      "inner_shell_min_clearance_mm": round(m["inner_shell_min_clearance_m"] * 1e3, 3),
                      "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


class BallPressWorld(PressWorld):
    """Compute sphere overlap from the nearest gel vertex at each commanded pose."""

    def __init__(self, scenario, fingertip: FingertipModel | None = None):
        from .scene import build_mjcf_ball

        self.fingertip = fingertip or FingertipModel()
        self.scenario = scenario
        self.ball = scenario.ball
        self.xml = build_mjcf_ball(self.fingertip, self.ball)
        self.model = mujoco.MjModel.from_xml_string(self.xml, assets=self.fingertip.mj_assets())
        self.data = mujoco.MjData(self.model)
        self.mocap_id = self.model.body("fingertip").mocapid[0]
        self.normal = np.array([0.0, 0.0, 1.0])
        self._gel = self.fingertip.vertices_m("gel")
        self._rigid = self.fingertip.vertices_m("rigid")
        self._shell = self.fingertip.vertices_m("inner_shell")
        self.set_contact_angle(scenario.contact_angle_deg)

    def sphere_distance(self, vertices_body: np.ndarray, body_pos: np.ndarray) -> float:
        # The servo queries the same rigid meshes thousands of times per stroke.
        # Search in body coordinates, then evaluate the original world-frame gap.
        from scipy.spatial import cKDTree

        for name in ("_gel", "_shell", "_rigid"):
            if vertices_body is getattr(self, name):
                trees = self.__dict__.setdefault("_vertex_trees", {})
                if name not in trees or trees[name][0] is not vertices_body:
                    trees[name] = (vertices_body, cKDTree(vertices_body))
                point = self.R.T @ (self.ball.centre_world_m - body_pos)
                _, i = trees[name][1].query(point)
                vertices_body = vertices_body[i:i+1]
                break
        x = vertices_body @ self.R.T + body_pos
        return float(np.min(np.linalg.norm(x - self.ball.centre_world_m, axis=1)) - self.ball.radius_m)

    def clearances(self, body_pos: np.ndarray) -> tuple[float, float]:
        return self.sphere_distance(self._rigid, body_pos), self.sphere_distance(self._shell, body_pos)

    def run(self, record_hz: float = param("geometry.camera_clock.record_hz")) -> WorldRecord:
        record = super().run(record_hz)
        travel = record.commanded_gap_m
        record.commanded_gap_m = np.array([self.sphere_distance(self._gel, p) for p in record.fingertip_pos_m])
        m = record.metadata
        m["object"] = "ball"
        m["gap_definition"] = ("signed distance of the undeformed gel to the ball, min over the gel mesh "
                               "vertices of |x - c| - R; negative = nominal overlap")
        m["travel_definition"] = ("program position along +z of the plate support point relative to the ball "
                                  "top (world.trajectory.gap_at of the program); not stored, reconstructible")
        m["travel_min_m"] = float(travel.min())
        m["commanded_gap_min_m"] = float(record.commanded_gap_m.min())
        m["valid"] = not m["fixture_interference"]
        m["pose_convention"] = ("ball fixed (centre at world (0, 0, -R), top at the origin, outward normal +z "
                                "there); fingertip rotates, poses identical to the plate world")
        m["gel_support_point_note"] = ("gel_support_point_body_m is the PLATE support point, used only to place "
                                       "the poses; it is not the gel point nearest the ball")
        i = int(np.argmin(record.commanded_gap_m))
        x = self._gel @ self.R.T + record.fingertip_pos_m[i]
        m["gel_nearest_ball_body_m_at_min_gap"] = self._gel[int(np.argmin(
            np.linalg.norm(x - self.ball.centre_world_m, axis=1)))].tolist()
        return record


class StrokeWorld(PressWorld):
    """``PressWorld`` driven by a ``StrokeProgram``: after the press and hold, the fingertip
    moves along the plate in ``direction_body`` (projected onto the plate plane in world).
    ``commanded_gap_m`` keeps its plate meaning (a translation along the plate does not
    change the normal gap). Phases index ``STROKE_PHASES``; ``PHASES`` is untouched.
    """

    def __init__(self, scenario, fingertip: FingertipModel | None = None):
        super().__init__(PressScenario(scenario.contact_angle_deg, PressProgram(depth_m=scenario.program.depth_m),
                                       scenario.plate), fingertip)
        self.scenario = scenario
        self.stroke_program = scenario.program

    @property
    def stroke_direction_world(self) -> np.ndarray:
        d = self.R @ np.asarray(self.stroke_program.direction_body, float)
        d = d - (d @ self.normal) * self.normal
        if np.linalg.norm(d) < 1e-6:
            raise ValueError("stroke direction is normal to the plate")
        return d / np.linalg.norm(d)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.set_gap(self.stroke_program.clearance_m)
        mujoco.mj_forward(self.model, self.data)

    def run(self, record_hz: float = param("geometry.camera_clock.record_hz")) -> WorldRecord:
        from .trajectory import STROKE_PHASES, stroke_at, stroke_duration_s

        p = self.stroke_program
        n_steps = int(np.ceil(stroke_duration_s(p) / PHYSICS_DT_S))
        every = max(1, int(round(1.0 / (record_hz * PHYSICS_DT_S))))
        self.reset()
        body = self.model.body("fingertip").id
        direction = self.stroke_direction_world
        rows = {k: [] for k in ("t", "phase", "gap", "pos", "quat", "rigid", "shell")}
        for step in range(1, n_steps + 1):
            t = step * PHYSICS_DT_S
            gap, off, phase = stroke_at(p, np.array([t]))
            self.data.mocap_pos[self.mocap_id] = self.body_position(float(gap[0])) + direction * float(off[0])
            self.data.mocap_quat[self.mocap_id] = self.quat
            mujoco.mj_step(self.model, self.data)
            if step % every == 0:
                pos = self.data.xpos[body].copy()
                rigid, shell = self.clearances(pos)
                for key, value in (("t", t), ("phase", int(phase[0])), ("gap", float(gap[0])), ("pos", pos),
                                   ("quat", self.data.xquat[body].copy()), ("rigid", rigid), ("shell", shell)):
                    rows[key].append(value)
        t_s, pos = np.asarray(rows["t"]), np.asarray(rows["pos"])
        vel = np.gradient(pos, t_s, axis=0)
        rigid, shell = np.asarray(rows["rigid"]), np.asarray(rows["shell"])
        interference = bool(np.any(rigid < 0.0))
        metadata = {
            "schema": SCHEMA, "layer": 1,
            "engine": {"name": "mujoco", "version": mujoco.__version__, "physics_dt_s": PHYSICS_DT_S},
            "force_feedback_to_layer1": False,
            "pose_convention": "plate fixed (world z = 0, normal +z); fingertip rotates; lateral stroke along "
                               "the plate after the hold",
            "record_hz": 1.0 / (every * PHYSICS_DT_S),
            "phases": list(STROKE_PHASES),
            "scenario": self.scenario.to_dict(),
            "contact_angle_deg": self.contact_angle_deg,
            "fingertip": self.fingertip.to_dict(), "fingertip_variant": self.fingertip.variant.ref(),
            "gel_support_point_body_m": self.support_body.tolist(),
            "stroke_direction_world": direction.tolist(),
            "gap_definition": "signed distance from the undeformed gel support point to the plate "
                              "along the plate normal; negative = nominal overlap",
            "frames": len(t_s),
            "rigid_min_clearance_m": float(rigid.min()),
            "inner_shell_min_clearance_m": float(shell.min()),
            "fixture_interference": interference,
            "gel_bottom_out": bool(np.any(shell < 0.0)),
            "valid": not interference,
            "warnings": [],
            "invalid_reason": "fixture passes through the plate" if interference else "",
        }
        return WorldRecord(metadata, t_s, np.asarray(rows["phase"], dtype=np.int16), np.asarray(rows["gap"]),
                           pos, np.asarray(rows["quat"]), vel, rigid, shell)


class BallStrokeWorld(BallPressWorld):
    """``BallPressWorld`` with a lateral stroke: press the fixed ball, hold, move along the world
    xy plane (``BallStrokeScenario.direction_world``), hold, release. The world z of the pressed
    pose is kept, so the overlap with the ball falls as the gel moves off it; ``commanded_gap_m``
    is computed from the ball at every pose (layer 1, gel vertices). Phases index ``STROKE_PHASES``.
    """

    def __init__(self, scenario, fingertip: FingertipModel | None = None):
        super().__init__(BallPressScenario(scenario.contact_angle_deg,
                                          PressProgram(depth_m=scenario.program.depth_m), scenario.ball), fingertip)
        self.scenario = scenario
        self.stroke_program = scenario.program
        d = np.asarray(scenario.direction_world, float)
        d = d - (d @ self.normal) * self.normal
        self._direction = d / np.linalg.norm(d)
        self.follow_surface = bool(getattr(scenario, "follow_surface", False))

    def servo_dz(self, offset_m: float) -> float:
        """Compute the vertical shift required to maintain the commanded indentation."""
        if not self.follow_surface or not offset_m > 0.0:
            return 0.0
        key = float(offset_m)
        cache = self.__dict__.setdefault("_servo_cache", {})
        if key not in cache:
            depth = self.stroke_program.depth_m
            p = np.asarray(self.body_position(-depth), float) + self._direction * key
            z0 = p[2]
            for _ in range(20):
                corr = self.sphere_distance(self._gel, p) + depth
                if abs(corr) < 1e-14:
                    break
                p[2] -= corr
            cache[key] = float(z0 - p[2])
        return cache[key]

    def stroke_pose(self, gap_m: float, offset_m: float) -> np.ndarray:
        pos = np.asarray(self.body_position(gap_m), float) + self._direction * offset_m
        pos[2] -= self.servo_dz(offset_m)
        return pos

    def run(self, record_hz: float = param("geometry.camera_clock.record_hz")) -> WorldRecord:
        from .trajectory import STROKE_PHASES, stroke_at, stroke_duration_s

        p = self.stroke_program
        n_steps = int(np.ceil(stroke_duration_s(p) / PHYSICS_DT_S))
        every = max(1, int(round(1.0 / (record_hz * PHYSICS_DT_S))))
        self.reset()
        body = self.model.body("fingertip").id
        rows = {k: [] for k in ("t", "phase", "pos", "quat")}
        for step in range(1, n_steps + 1):
            t = step * PHYSICS_DT_S
            gap, off, phase = stroke_at(p, np.array([t]))
            self.data.mocap_pos[self.mocap_id] = self.stroke_pose(float(gap[0]), float(off[0]))
            self.data.mocap_quat[self.mocap_id] = self.quat
            mujoco.mj_step(self.model, self.data)
            if step % every == 0:
                for key, value in (("t", t), ("phase", int(phase[0])), ("pos", self.data.xpos[body].copy()),
                                   ("quat", self.data.xquat[body].copy())):
                    rows[key].append(value)
        t_s, pos = np.asarray(rows["t"]), np.asarray(rows["pos"])
        vel = np.gradient(pos, t_s, axis=0)
        gap = np.array([self.sphere_distance(self._gel, q) for q in pos])
        rigid = np.array([self.sphere_distance(self._rigid, q) for q in pos])
        shell = np.array([self.sphere_distance(self._shell, q) for q in pos])
        interference = bool(np.any(rigid < 0.0))
        metadata = {
            "schema": SCHEMA, "layer": 1,
            "engine": {"name": "mujoco", "version": mujoco.__version__, "physics_dt_s": PHYSICS_DT_S},
            "force_feedback_to_layer1": False,
            "pose_convention": "ball fixed (top at the world origin, outward normal +z); fingertip rotates; "
                               "lateral stroke in the world xy plane after the hold, at the pressed world z",
            "record_hz": 1.0 / (every * PHYSICS_DT_S),
            "phases": list(STROKE_PHASES),
            "scenario": self.scenario.to_dict(),
            "contact_angle_deg": self.contact_angle_deg,
            "fingertip": self.fingertip.to_dict(), "fingertip_variant": self.fingertip.variant.ref(),
            "gel_support_point_body_m": self.support_body.tolist(),
            "stroke_direction_world": self._direction.tolist(),
            "follow_surface": self.follow_surface,
            "object": "ball",
            "gap_definition": "min over the gel mesh vertices of |x - c| - R (signed distance to the ball)",
            "frames": len(t_s),
            "rigid_min_clearance_m": float(rigid.min()),
            "inner_shell_min_clearance_m": float(shell.min()),
            "fixture_interference": interference,
            "gel_bottom_out": bool(np.any(shell < 0.0)),
            "valid": not interference,
            "warnings": [],
            "invalid_reason": "fixture passes through the ball" if interference else "",
        }
        return WorldRecord(metadata, t_s, np.asarray(rows["phase"], dtype=np.int16), gap, pos,
                           np.asarray(rows["quat"]), vel, rigid, shell)
