"""Synthetic screen crops keep regression tests independent of any game assets."""

from math import dist, sqrt

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.vision import detect, estimate_radius


def table(r=14):
    return np.full((round(28.5 * r), 57 * r, 3), (38, 91, 43), np.uint8)


@pytest.mark.parametrize("r", [8, 14, 22])
def test_rack_with_stripes_ghost_and_stick(r):
    frame = table(r)
    colors = [
        (23, 205, 226), (56, 97, 224), (183, 49, 117), (219, 70, 28), (9, 10, 7),
        (16, 10, 196), (44, 30, 120), (55, 130, 26), (16, 53, 103), (11, 97, 217),
        (67, 157, 21), (34, 47, 103), (174, 46, 126), (20, 180, 226), (187, 50, 21),
    ]
    rack = []
    for row in range(5):
        for i in range(row + 1):
            center = (round((14 - row * sqrt(3)) * r), (14 - row + 2 * i) * r)
            cv.circle(frame, center, r, colors[len(rack)], -1, cv.LINE_AA)
            if row > 2:
                patch = (center[0] - round(0.24 * r), center[1])
                cv.circle(frame, patch, round(0.68 * r), (231, 220, 236), -1, cv.LINE_AA)
            rack.append(center)

    cue, marker = (43 * r, 14 * r), (16 * r, 14 * r)
    cv.line(frame, cue, marker, (250, 250, 250), round(r * 0.17), cv.LINE_AA)
    cv.circle(frame, cue, r, (232, 231, 239), -1, cv.LINE_AA)
    cv.circle(frame, marker, r, (216, 226, 214), -1, cv.LINE_AA)
    cv.line(frame, (44 * r + 2, 14 * r), (57 * r, 14 * r), (153, 168, 200), round(0.34 * r))

    assert estimate_radius(frame) == r
    result = detect(frame)
    assert result.cue == pytest.approx(cue, abs=1)
    assert result.direction == pytest.approx((-1, 0), abs=0.005)
    assert len(result.balls) == 15
    for point in rack:
        assert min(dist(point, p) for p in result.balls) < 0.23 * r


@pytest.mark.parametrize("vector", [(3, 4), (-4, -3), (0, -5), (5, 0)])
def test_cut_direction_and_explicit_radius(vector):
    frame = table()
    cue = (390, 200)
    dx, dy = vector
    marker = (cue[0] + 30 * dx, cue[1] + 30 * dy)
    # Place the target off the aim ray, touching the ghost at a cut angle.
    target = (marker[0] + 3 * dx - 4 * dy, marker[1] + 4 * dx + 3 * dy)
    cv.line(frame, cue, marker, (245, 245, 245), 2, cv.LINE_AA)
    cv.circle(frame, cue, 12, (235, 235, 235), -1, cv.LINE_AA)
    cv.circle(frame, marker, 12, (222, 222, 222), -1, cv.LINE_AA)
    cv.circle(frame, target, 12, (20, 15, 220), -1, cv.LINE_AA)

    result = detect(frame, radius=12)
    assert result.radius == 12
    assert result.cue == pytest.approx(cue, abs=1)
    assert result.direction == pytest.approx((dx / 5, dy / 5), abs=0.01)
    assert len(result.balls) == 1
    assert result.balls[0] == pytest.approx(target, abs=1)


def test_no_guide_guessed_from_pockets_or_unrelated_line():
    frame = table()
    for y in (0, frame.shape[0]):
        for x in (0, frame.shape[1] // 2, frame.shape[1]):
            cv.circle(frame, (x, y), 23, (10, 10, 10), -1, cv.LINE_AA)
            cv.circle(frame, (x, y), 23, (81, 99, 117), 3, cv.LINE_AA)
    cv.line(frame, (20, 50), (500, 50), (252, 252, 252), 3)
    cv.circle(frame, (100, 200), 14, (8, 10, 210), -1)
    result = detect(frame)
    assert result.cue is result.direction is None
    assert len(result.balls) == 1

    cv.circle(frame, (500, 155), 14, (222, 225, 231), -1)
    result = detect(frame)
    assert result.cue == pytest.approx((500, 155), abs=1)
    assert result.direction is None


def test_empty_cloth_and_invalid_parameters():
    result = detect(table())
    assert result.cue is result.direction is None
    assert result.balls == []
    with pytest.raises(ValueError):
        detect(table(), radius=float("nan"))
    with pytest.raises(ValueError):
        detect(table()[:, :, 0])


def test_blue_cloth_and_obstructed_capture():
    frame = table()
    frame[:] = (160, 92, 17)
    cv.circle(frame, (240, 172), 14, (237, 237, 237), -1)
    assert detect(frame).cue == pytest.approx((240, 172), abs=1)
    noisy = np.random.default_rng(42).integers(0, 256, frame.shape, dtype=np.uint8)
    result = detect(noisy)
    assert result.cue is None and result.balls == []


def test_clipped_rail_ball_keeps_its_center():
    frame = table()
    cv.circle(frame, (9, 198), 14, (205, 13, 112), -1, cv.LINE_AA)
    cv.circle(frame, (15, 198), 5, (228, 225, 235), -1, cv.LINE_AA)
    result = detect(frame)
    assert len(result.balls) == 1
    assert result.balls[0] == pytest.approx((9, 198), abs=1.5)


@pytest.mark.parametrize("proportion", [28.5, 44.5, 68])
def test_estimate_radius_on_a_sparse_table(proportion):
    frame = table()
    radius = round(frame.shape[0] / proportion)
    cv.circle(frame, (150, 180), radius, (230, 232, 232), -1, cv.LINE_AA)
    cv.circle(frame, (300, 250), radius, (10, 40, 190), -1, cv.LINE_AA)
    assert estimate_radius(frame) == frame.shape[0] / proportion


def test_estimate_radius_ignores_a_white_patch_and_falls_back():
    frame = table()
    assert estimate_radius(frame) == 14
    cv.circle(frame, (200, 250), 14, (120, 20, 45), -1)
    cv.circle(frame, (200, 250), 9, (240, 240, 240), -1)
    cv.circle(frame, (300, 200), 9, (50, 20, 230), -1)
    assert estimate_radius(frame) == 14
