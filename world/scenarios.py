"""Synthetic flat-plate and sphere programs in SI units. The plate is fixed."""

from __future__ import annotations

from tre_config import param

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PlateSpec:
    """A rigid horizontal plate whose top surface is the world plane z = 0."""

    plate_id: str = param("geometry.scenarios.PlateSpec.plate_id")
    material_id: str = param("geometry.scenarios.PlateSpec.material_id")
    size_m: tuple[float, float, float] = tuple(param("geometry.scenarios.PlateSpec.size_m"))
    rgba: tuple[float, float, float, float] = tuple(param("geometry.scenarios.PlateSpec.rgba"))

    @property
    def normal_world(self) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0])

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PressProgram:
    """Approach, press to a nominal depth, hold, release, retract, along the plate normal."""

    depth_m: float = param("geometry.scenarios.PressProgram.depth_m")
    press_rate_mps: float = param("geometry.scenarios.PressProgram.press_rate_mps")
    approach_rate_mps: float = param("geometry.scenarios.PressProgram.approach_rate_mps")
    clearance_m: float = param("geometry.scenarios.PressProgram.clearance_m")
    slow_zone_m: float = param("geometry.scenarios.PressProgram.slow_zone_m")
    pre_s: float = param("geometry.scenarios.PressProgram.pre_s")
    hold_s: float = param("geometry.scenarios.PressProgram.hold_s")
    post_s: float = param("geometry.scenarios.PressProgram.post_s")

    def __post_init__(self):
        if not 0.0 < self.depth_m <= param("geometry.scenarios.max_depth_m"):
            raise ValueError("depth outside the configured positive range")
        if self.press_rate_mps <= 0 or self.approach_rate_mps <= 0:
            raise ValueError("rates must be positive")
        if self.clearance_m <= self.slow_zone_m:
            raise ValueError("clearance must exceed the slow zone")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PressScenario:
    contact_angle_deg: float = param("geometry.scenarios.PressScenario.contact_angle_deg")
    program: PressProgram = PressProgram()
    plate: PlateSpec = PlateSpec()

    def __post_init__(self):
        if not abs(self.contact_angle_deg) <= param("geometry.scenarios.max_abs_angle_deg"):
            raise ValueError("contact angle outside configured range")

    @property
    def name(self) -> str:
        return f"angle{self.contact_angle_deg:+g}_depth{self.program.depth_m * 1e3:g}mm"

    def to_dict(self) -> dict:
        return {"contact_angle_deg": self.contact_angle_deg, "program": self.program.to_dict(),
                "plate": self.plate.to_dict()}


#: Default matrix: three contact angles x three depths, normal press.
CONTACT_ANGLES_DEG = tuple(param("geometry.scenarios.contact_angles_deg"))
DEPTHS_M = tuple(param("geometry.scenarios.depths_m"))


def classic_matrix() -> list[PressScenario]:
    return [PressScenario(angle, PressProgram(depth_m=depth))
            for angle in CONTACT_ANGLES_DEG for depth in DEPTHS_M]


@dataclass(frozen=True)
class BallSpec:
    """A fixed rigid sphere whose top is the world origin (outward normal +z there).

    Ideal sphere for the synthetic press and stroke matrix.
    """

    ball_id: str = param("geometry.scenarios.BallSpec.ball_id")
    material_id: str = param("geometry.scenarios.BallSpec.material_id")
    radius_m: float = param("geometry.scenarios.BallSpec.radius_m")
    rgba: tuple[float, float, float, float] = tuple(param("geometry.scenarios.BallSpec.rgba"))

    @property
    def centre_world_m(self) -> np.ndarray:
        return np.array([0.0, 0.0, -self.radius_m])

    def to_dict(self) -> dict:
        return {**asdict(self), "centre_world_m": self.centre_world_m.tolist()}


@dataclass(frozen=True)
class BallPressScenario:
    """The fingertip presses a fixed ball along world -z, at a contact angle.

    The program moves the fingertip exactly as in the plate scenario (``travel`` = the
    plate-equivalent gap of the plate support point along +z), so at zero travel the
    plate support point touches the ball top. The recorded ``commanded_gap_m`` is the
    gel-to-sphere signed distance, computed by layer 1 on its own gel vertices.
    """

    contact_angle_deg: float = param("geometry.scenarios.BallPressScenario.contact_angle_deg")
    program: PressProgram = PressProgram(**param("geometry.scenarios.BallPressScenario.program"))
    ball: BallSpec = BallSpec()

    def __post_init__(self):
        if not abs(self.contact_angle_deg) <= param("geometry.scenarios.max_abs_angle_deg"):
            raise ValueError("contact angle outside configured range")

    @property
    def name(self) -> str:
        return f"ball_angle{self.contact_angle_deg:+g}_depth{self.program.depth_m * 1e3:g}mm"

    def to_dict(self) -> dict:
        return {"object": "ball", "contact_angle_deg": self.contact_angle_deg,
                "program": self.program.to_dict(), "ball": self.ball.to_dict()}


BALL_ANGLES_DEG = tuple(param("geometry.scenarios.ball_angles_deg"))
BALL_DEPTHS_M = tuple(param("geometry.scenarios.ball_depths_m"))


def ball_matrix() -> list[BallPressScenario]:
    return [BallPressScenario(angle, PressProgram(depth_m=depth)) for angle in BALL_ANGLES_DEG for depth in BALL_DEPTHS_M]


@dataclass(frozen=True)
class StrokeProgram:
    """Press to a depth, hold, stroke along the plate, hold, release.

    ``direction_body`` is given in the fingertip (body) frame and projected onto the
    plate plane in world; default body +x, the lateral axis of the probe. Approach,
    press, release and retract rates and clearances follow ``PressProgram``.
    """

    depth_m: float = param("geometry.scenarios.StrokeProgram.depth_m")
    direction_body: tuple[float, float, float] = tuple(param("geometry.scenarios.StrokeProgram.direction_body"))
    length_m: float = param("geometry.scenarios.StrokeProgram.length_m")
    stroke_rate_mps: float = param("geometry.scenarios.StrokeProgram.stroke_rate_mps")
    press_rate_mps: float = param("geometry.scenarios.StrokeProgram.press_rate_mps")
    approach_rate_mps: float = param("geometry.scenarios.StrokeProgram.approach_rate_mps")
    clearance_m: float = param("geometry.scenarios.StrokeProgram.clearance_m")
    slow_zone_m: float = param("geometry.scenarios.StrokeProgram.slow_zone_m")
    pre_s: float = param("geometry.scenarios.StrokeProgram.pre_s")
    hold_s: float = param("geometry.scenarios.StrokeProgram.hold_s")
    hold2_s: float = param("geometry.scenarios.StrokeProgram.hold2_s")
    post_s: float = param("geometry.scenarios.StrokeProgram.post_s")

    def __post_init__(self):
        if not 0.0 < self.depth_m <= param("geometry.scenarios.max_depth_m"):
            raise ValueError("depth outside the configured positive range")
        if self.stroke_rate_mps <= 0 or self.length_m <= 0:
            raise ValueError("stroke length and rate must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StrokeScenario:
    contact_angle_deg: float = param("geometry.scenarios.StrokeScenario.contact_angle_deg")
    program: StrokeProgram = StrokeProgram()
    plate: PlateSpec = PlateSpec()

    @property
    def name(self) -> str:
        return (f"stroke_angle{self.contact_angle_deg:+g}_depth{self.program.depth_m * 1e3:g}mm_"
                f"len{self.program.length_m * 1e3:g}mm")

    def to_dict(self) -> dict:
        return {"object": "plate", "program_type": "stroke", "contact_angle_deg": self.contact_angle_deg,
                "program": self.program.to_dict(), "plate": self.plate.to_dict()}


@dataclass(frozen=True)
class BallStrokeScenario:
    """Slide across the sphere at fixed height or constant nominal indentation."""

    contact_angle_deg: float = param("geometry.scenarios.BallStrokeScenario.contact_angle_deg")
    program: StrokeProgram = StrokeProgram(**param("geometry.scenarios.BallStrokeScenario.program"))
    ball: BallSpec = BallSpec()
    direction_world: tuple[float, float, float] = tuple(param("geometry.scenarios.BallStrokeScenario.direction_world"))
    follow_surface: bool = param("geometry.scenarios.BallStrokeScenario.follow_surface")

    #: The default follows the ball surface (constant indentation); the fixed-height variant is a


    def __post_init__(self):
        d = np.asarray(self.direction_world, float)
        if not np.isclose(d @ np.array([0.0, 0.0, 1.0]), 0.0) or np.linalg.norm(d) < param("geometry.scenarios.min_direction_norm"):
            raise ValueError("the ball stroke runs in the world xy plane")

    @property
    def name(self) -> str:
        axis = "x" if abs(self.direction_world[0]) > abs(self.direction_world[1]) else "y"
        mode = "surf" if self.follow_surface else "flat"
        return (f"ballstroke_{axis}_{mode}_angle{self.contact_angle_deg:+g}_"
                f"depth{self.program.depth_m * 1e3:g}mm_len{self.program.length_m * 1e3:g}mm_"
                f"v{self.program.stroke_rate_mps * 1e3:g}")

    def to_dict(self) -> dict:
        return {"object": "ball", "program_type": "ball_stroke", "contact_angle_deg": self.contact_angle_deg,
                "program": self.program.to_dict(), "ball": self.ball.to_dict(),
                "direction_world": list(self.direction_world), "follow_surface": self.follow_surface}


