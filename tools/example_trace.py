"""Build the local plot from one generated synthetic stroke. Run after the matrix build."""
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tre_config import param
from episode_contract import EpisodeV2
from episode_contract.markers import marker_uv_crop

EXAMPLE = param("trace.episode")


def render(episode):
    width, height = 1080, 398
    fg, muted, grid, blue, red = "#122e43", "#476275", "#dbe4e9", "#006783", "#c94d29"
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 {width} {height}",
                     width=str(width), height=str(height), role="img")
    ET.SubElement(svg, "title").text = "Synthetic stroke on the reference elastomer"
    ET.SubElement(svg, "desc").text = "Forces over time and a snapshot of virtual marker displacement."

    def tag(kind, **kw):
        return ET.SubElement(svg, kind, {k.replace("_", "-"): str(v) for k, v in kw.items()})

    def label(x, y, string, size=15, color=muted, weight=400, anchor="start"):
        tag("text", x=x, y=y, font_family="Arial, sans-serif", font_size=size, font_weight=weight,
            text_anchor=anchor, fill=color).text = string

    def line(x1, y1, x2, y2, color=grid, thickness=1):
        tag("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=thickness)

    t, out = episode.t_s, episode.out
    force = out.force_contact_n
    frame = int(np.argmin(abs(t - param("trace.frame_time_s"))))
    tag("rect", width=width, height=height, rx=14, fill="#f7fafb")
    label(32, 36, "REFERENCE MATERIAL    /    SYNTHETIC STROKE", 14, blue, 700)
    label(32, 72, "Force during a stroke", 25, fg, 700)
    label(674, 72, "Marker motion", 25, fg, 700)
    label(1046, 72, f"{t[frame]:.2f} s", 17, fg, 600, "end")
    line(646, 42, 646, 362)
    left, bottom, span, yscale = 84, 306, 530, 190
    for value in np.arange(*param("trace.force_ticks_n")):
        y = bottom - value * yscale
        line(left, y, left + span, y)
        label(left - 12, y + 5, f"{value:.2f}", 14, muted, 400, "end")
    label(34, 103, "N", 14, fg, 700)
    xx = left + span * t / t[-1]
    for sec in range(int(t[-1]) + 1):
        x = left + span * sec / t[-1]
        label(x, bottom + 23, f"{sec} s", 14, muted, 400, "middle")
    tag("line", x1=xx[frame], x2=xx[frame], y1=110, y2=bottom, stroke=muted, stroke_dasharray="4 4")
    for values, color, x0, text in [(force[:, 0], blue, 84, "Normal force"),
                                     (np.linalg.norm(force[:, 1:], axis=1), red, 300, "Tangential magnitude")]:
        ok = np.isfinite(values)
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xx[ok], bottom - yscale * values[ok]))
        tag("polyline", points=coords, fill="none", stroke=color, stroke_width=2.6, stroke_linejoin="round")
        line(x0, 365, x0+26, 365, color, 3)
        label(x0+34, 370, text, 15, fg)
    tag("rect", x=674, y=98, width=370, height=232, rx=6, fill="#e7eff2")
    for point, disp, valid in zip(marker_uv_crop(), out.marker_disp_px[frame], out.marker_valid[frame]):
        if valid:
            start = np.array([674, 98]) + point * (370/param("geometry.markers.full_px")[0])
            end = start + 2 * disp * (370/param("geometry.markers.full_px")[0])
            x, y, u, v = (round(float(a), 1) for a in (*start, *end))
            line(x, y, u, v, blue, 1.4)
            tag("circle", cx=x, cy=y, r=1.6, fill=red)
    label(674, 370, "Reference dots", 15, red, 600)
    label(822, 370, "Displacement ×2", 15, blue, 600)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    ep = EpisodeV2.load(ROOT/"experiments/layer3/episodes"/EXAMPLE)
    output = ROOT/"experiments/stroke.svg"
    output.parent.mkdir(exist_ok=True)
    output.write_text(render(ep), encoding="utf-8")
