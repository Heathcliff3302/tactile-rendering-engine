"""Central projection with a configurable Kannala-Brandt polynomial. Default is equidistant."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from world.variant import FingertipVariant, active_variant


_SPEC = active_variant().camera
PITCH_MM = float(_SPEC["pitch_mm"])
SPEC_F_MM = float(_SPEC["f_mm"])
SPEC_K = tuple(float(x) for x in _SPEC["k"])


@dataclass(frozen=True)
class FisheyeCamera:
    width: int = int(_SPEC["width"])
    height: int = int(_SPEC["height"])
    f_mm: float = SPEC_F_MM
    pitch_mm: float = PITCH_MM
    k: tuple[float, float, float, float] = SPEC_K
    cx: float | None = _SPEC["cx"]
    cy: float | None = _SPEC["cy"]
    provenance: str = _SPEC["provenance"]
    source: str = _SPEC["source"]

    @classmethod
    def from_variant(cls, variant: FingertipVariant) -> "FisheyeCamera":
        c = variant.camera
        return cls(int(c["width"]), int(c["height"]), float(c["f_mm"]), float(c["pitch_mm"]),
                   tuple(float(x) for x in c["k"]), c["cx"], c["cy"], c["provenance"], c["source"])

    @property
    def fx(self) -> float:
        return self.f_mm / self.pitch_mm

    @property
    def principal_point(self) -> tuple[float, float]:
        return (self.cx if self.cx is not None else (self.width - 1) / 2,
                self.cy if self.cy is not None else (self.height - 1) / 2)

    def downsampled(self, factor: int) -> "FisheyeCamera":
        """Same camera, binned ``factor`` x ``factor`` (pixel pitch x factor)."""
        cx, cy = self.principal_point
        return FisheyeCamera(self.width // factor, self.height // factor, self.f_mm, self.pitch_mm * factor,
                             self.k, (cx + 0.5) / factor - 0.5, (cy + 0.5) / factor - 0.5,
                             self.provenance, self.source + f"; binned {factor}x{factor}")

    def distorted_angle(self, theta: np.ndarray) -> np.ndarray:
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def undistort_angle(self, theta_d: np.ndarray) -> np.ndarray:
        """Invert theta_d = theta (1 + ...) by Newton iteration."""
        theta = np.array(theta_d, dtype=float)
        k1, k2, k3, k4 = self.k
        for _ in range(30):
            t2 = theta * theta
            f = self.distorted_angle(theta) - theta_d
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            theta = theta - f / df
        return theta

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Unit ray directions in the camera frame for pixel coordinates (u, v)."""
        cx, cy = self.principal_point
        xd, yd = (np.asarray(u) - cx) / self.fx, (np.asarray(v) - cy) / self.fx
        rd = np.hypot(xd, yd)
        theta = self.undistort_angle(rd)
        scale = np.where(rd > 0, np.sin(theta) / np.where(rd > 0, rd, 1.0), 0.0)
        return np.stack([xd * scale, yd * scale, np.cos(theta)], axis=-1)

    def project(self, directions: np.ndarray) -> np.ndarray:
        """Camera-frame directions -> pixel coordinates (u, v)."""
        d = np.asarray(directions, dtype=float)
        theta = np.arctan2(np.hypot(d[..., 0], d[..., 1]), d[..., 2])
        phi = np.arctan2(d[..., 1], d[..., 0])
        rd = self.distorted_angle(theta)
        cx, cy = self.principal_point
        return np.stack([cx + self.fx * rd * np.cos(phi), cy + self.fx * rd * np.sin(phi)], axis=-1)

    def to_dict(self) -> dict:
        out = asdict(self)
        out.update({"fx_px": self.fx, "principal_point_px": list(self.principal_point)})
        return out


def camera_frame_body(variant: FingertipVariant | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(origin mm, 3x3 matrix whose columns are camera x, y, z) in the body frame, for ``variant``
    (default: the active one)."""
    variant = variant or active_variant()
    z = variant.optical_axis
    x = np.array([1.0, 0.0, 0.0]) - z * z[0]
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return variant.lens_centre_mm.copy(), np.column_stack([x, y, z])
