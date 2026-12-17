"""Perspective calibration on synthetic tables without private captures."""

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.corners import find_corners
from snooker_guide.table import find_table


def scene(points, felt=(46, 102, 42)):
    frame = np.full((540, 960, 3), (28, 38, 57), np.uint8)
    frame[80:460, 100:860] = felt
    corners = np.array(points, np.int32)
    lip = corners + np.array([(-7, -5), (7, -5), (7, 5), (-7, 5)], np.int32)
    cv.fillConvexPoly(frame, lip, tuple(v // 2 for v in felt))
    cv.fillConvexPoly(frame, corners, felt)
    for p in [*corners, (corners[0] + corners[1]) // 2, (corners[2] + corners[3]) // 2]:
        cv.circle(frame, tuple(p), 20, (8, 8, 8), -1)
    # A cue crossing one side, a ball against another and part of a UI panel.
    cv.line(frame, (735, 246), (930, 280), (206, 155, 168), 8)
    cv.circle(frame, (156, 305), 12, (247, 247, 247), -1)
    cv.rectangle(frame, (580, 408), (675, 467), (220, 210, 240), -1)
    noise = np.random.default_rng(7).normal(0, 2, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("felt", [(46, 102, 42), (156, 93, 25)])
def test_refine_detected_bounds_with_pockets_and_obstructions(scale, felt):
    points = [(151, 110), (809, 110), (819, 430), (141, 430)]
    frame = cv.resize(scene(points, felt), None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    bounds = find_table(frame)
    assert bounds is not None
    actual = find_corners(frame, bounds)
    # The far boundaries are exclusive, while fillConvexPoly includes them.
    expected = np.array([(151, 110), (810, 110), (820, 431), (141, 431)]) * scale
    np.testing.assert_allclose(actual, expected, atol=1.5)


def test_all_four_rails_slanted():
    points = [(138, 106), (812, 114), (818, 435), (143, 425)]
    corners = find_corners(scene(points), (141, 110, 815, 430))
    expected = [(138, 106), (813, 114), (819, 436), (143, 426)]
    np.testing.assert_allclose(corners, expected, atol=1.5)


def test_no_tilt_keeps_original_bounds_exactly():
    frame = scene([(146, 110), (813, 110), (813, 429), (146, 429)])
    bounds = (146, 110, 814, 430)
    assert find_corners(frame, bounds) == ((146, 110), (814, 110), (814, 430), (146, 430))


def test_obscured_rail_falls_back_to_rectangle():
    frame = scene([(151, 110), (809, 110), (819, 430), (141, 430)])
    frame[:, :200] = (40, 80, 40)
    bounds = (146, 110, 814, 430)
    assert find_corners(frame, bounds) == ((146, 110), (814, 110), (814, 430), (146, 430))
