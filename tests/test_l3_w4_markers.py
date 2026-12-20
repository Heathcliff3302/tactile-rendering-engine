"""Virtual marker correspondence between cropped and full pixel coordinates."""

import numpy as np
import pytest

from contact_field.acceptance_quantities import THRESHOLDS_Q
from contact_field.camera import FisheyeCamera
from contact_field.grid import build_grid
from contact_field.points import surface_to_uv
from contact_field.run import default_grid
from episode_contract import markers
from episode_contract.markers import (CROP_TOP, N_MARKERS, check_layout_uv, crop_to_full, full_to_crop,
                                      marker_layout, marker_uv_crop, marker_uv_full)
from tre_config import param

CASE = param("tests.l3_w4_markers")


@pytest.fixture(scope="module", params=["binned", "full"])
def layout(request):
    grid = default_grid(param("geometry.grid.binning")) if request.param == "binned" else build_grid(FisheyeCamera())
    return grid, marker_layout(grid)


def test_formula_and_index_order():
    uv = marker_uv_crop()
    width, height = CASE["crop_w"], CASE["crop_h"]
    cols, rows = CASE["cols"], CASE["rows"]
    assert uv.shape == (N_MARKERS, 2) == (CASE["n_markers"], 2)
    for m, (j, i) in enumerate((j, i) for i in range(rows) for j in range(cols)):
        assert uv[m, 0] == (j + 0.5) * width / cols - 0.5
        assert uv[m, 1] == (i + 0.5) * height / rows - 0.5
    edge = width / (2 * cols)
    assert uv[0, 0] == pytest.approx(edge - 0.5)
    assert uv[cols - 1, 0] == pytest.approx(width - edge - 0.5)


def test_crop_to_full_adds_expected_offset_and_leaves_the_band_rows_empty():
    crop, full = marker_uv_crop(), marker_uv_full()
    top = CASE["crop_top"]
    bottom = top + CASE["crop_h"]
    assert CROP_TOP == top
    np.testing.assert_array_equal(full[:, 0], crop[:, 0])
    np.testing.assert_array_equal(full[:, 1], crop[:, 1] + top)
    rows = np.round(full[:, 1]).astype(int)
    assert rows.min() >= top and rows.max() <= bottom - 1
    assert not np.any((rows < top) | (rows >= bottom))
    np.testing.assert_allclose(full_to_crop(full), crop, rtol=0, atol=1e-12)
    check_layout_uv(full)


def test_pixel_surface_pixel_round_trip(layout):
    grid, lay = layout
    assert lay.valid.sum() > CASE["valid_fraction"] * N_MARKERS
    back = surface_to_uv(lay.ref_surface_body_m[lay.valid])
    err = np.abs(back - lay.uv_full[lay.valid]).max()
    assert err <= THRESHOLDS_Q["g19_uv_roundtrip_px"], err


def test_invalid_markers_are_permanent_and_not_filled(layout):
    grid, lay = layout
    assert np.isnan(lay.ref_surface_body_m[~lay.valid]).all()
    again = marker_layout(grid)
    np.testing.assert_array_equal(again.valid, lay.valid)
    ref = lay.ref()
    assert ref["n_valid"] == int(lay.valid.sum()) and ref["n_markers"] == CASE["n_markers"]


def test_missing_crop_offset_is_caught():
    """Detect a missing vertical crop offset."""
    naive = marker_uv_crop()
    with pytest.raises(ValueError, match="outside the capture crop"):
        check_layout_uv(naive)


def test_missing_half_pixel_is_caught():
    """Detect a missing pixel-centre shift."""
    slipped = marker_uv_full()
    slipped[:, 0] += 0.5
    with pytest.raises(ValueError, match="pixel-centre"):
        check_layout_uv(slipped)
    slipped = marker_uv_full()
    slipped[:, 1] += 0.5
    with pytest.raises(ValueError, match="pixel-centre"):
        check_layout_uv(slipped)


def test_interpolating_on_the_missing_rows_is_refused(layout):
    """Points outside the crop cannot be interpolated."""
    grid, _ = layout
    for v in CASE["outside_rows"]:
        with pytest.raises(ValueError, match="does not contain"):
            full_to_crop(np.array([[CASE["column"], v]]))
    full_to_crop(np.array(CASE["edges"]))                   # crop pixel edges are inside
    # the gel surface exists in those rows, but no marker may be placed there by interpolation
    with pytest.raises(ValueError):
        check_layout_uv(np.vstack([marker_uv_full()[:-1], CASE["invalid_point"]]))


def test_layout_rule_is_recorded_as_assumed():
    assert "assumed" in markers.LAYOUT_RULE["status"] and len(markers.layout_rule_hash()) == 64
