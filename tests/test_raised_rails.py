"""Synthetic reconstructions of single-player banks with a raised lip and tilted camera."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.corners import auto_corners, tilted_pool
from snooker_guide.model import Shot
from snooker_guide.physics import trace
from snooker_guide.projection import TableView
from snooker_guide.table import find_table
from snooker_guide.vision import detect, estimate_radius


BANKS = [
    ((663, 530), (525, 851), ((664, 551), (532, 844)), ((673, 505), (860, 5)),
     [(362, 616), (457, 584)], (26, 23), -28),
    ((461, 437), (319, 479), ((442, 449), (335, 481)), ((487, 428), (1060, 226)),
     [(479, 546), (587, 569)], (28, 22), 0),
    ((480, 507), (649, 237), ((502, 493), (657, 245)), ((462, 531), (137, 931)),
     [(586, 422)], (23, 23), 0),
    ((1439, 472), (1602, 520), ((1460, 483), (1586, 522)), ((1413, 463), (844, 269)),
     [(940, 763)], (28, 22), 0),
]


def bank_scene(index):
    cue, marker, line, stick, targets, axes, angle = BANKS[index]
    frame = np.full((1080, 1920, 3), (35, 40, 74), np.uint8)
    felt = (45, 88, 41)
    frame[190:902, 265:1655] = felt
    corners = np.int32([(324, 226), (1596, 226), (1614, 863), (305, 863)])
    lip = corners + np.int32([(-14, -8), (14, -8), (14, 8), (-14, 8)])
    cv.fillConvexPoly(frame, lip, (15, 38, 14))
    cv.fillConvexPoly(frame, corners, felt)
    cv.line(frame, *stick, (153, 177, 210), 8, cv.LINE_AA)
    for pt in targets:
        cv.ellipse(frame, pt, (24, 22), 0, 0, 360, (27, 22, 218), -1, cv.LINE_AA)
    cv.ellipse(frame, cue, (23 if index == 0 else 26, 22), 0, 0, 360, (239, 225, 235), -1, cv.LINE_AA)
    cv.ellipse(frame, marker, axes, angle, 0, 360, (217, 225, 218), -1, cv.LINE_AA)
    cv.line(frame, *line, (255, 255, 255), 3, cv.LINE_AA)
    return frame


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("index", range(4), ids=["bottom", "left", "top", "right"])
def test_banks_reach_the_marker_then_the_observed_target(index, scale):
    frame = cv.resize(bank_scene(index), None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    quad = auto_corners(frame, find_table(frame))
    assert tilted_pool(quad)
    view = TableView(quad)
    crop = view.extract(frame)
    radius = estimate_radius(crop, tilted=True)
    assert radius == pytest.approx(22.5 * scale, abs=0.1)
    shot = Shot.from_detection(view.size, detect(crop, radius))
    assert shot.marker is not None
    assert len(shot.balls) == len(BANKS[index][4])
    path = shot.path(4, 1, rail_response=0.76)
    assert path[0].kind == "rail"
    assert dist(path[0].end, shot.marker) < 0.3 * radius
    # Contact measurements in the original lip-relative coordinate system.
    contact = [(217, 631), (5, 261), (330, 11), (1291, 301)][index]
    expected = ((contact[0] + 20) * scale, (contact[1] + 10) * scale)
    assert dist(path[0].end, expected) < 5 * scale
    if index == 2:
        assert path[1].kind == "rail"  # Clears the nearby stripe.
        assert path[1].end[1] > 0.95 * view.size[1]
    else:
        assert path[1].kind == "ball"
        if index in (0, 1):
            assert shot.balls[path[1].target] == min(shot.balls)
        if index == 1:
            assert path[2].kind == "ball"
            assert shot.balls[path[2].target] == max(shot.balls)


def test_preview_disambiguates_only_the_first_near_tangent():
    shot = Shot((1292, 646), 22.67, (164.12, 289.01), [(269.2, 202.42)],
                (0.51861, -0.85501), marker=(330.94, 13.97))
    assert shot.path(3, 1)[0].kind == "rail"
    shot.aim((330.94, 13.97))
    assert shot.marker is None
    assert shot.path(3, 1)[0].kind == "ball"


@pytest.mark.parametrize("preview,center", [
    ((780, 200), (500, 220)),  # Substantial overlap.
    ((780, 240), (500, 239)),  # Unrelated marker away from ray.
    ((482, 200), (500, 239)),  # Preview at the contact itself.
])
def test_preview_cannot_hide_clear_or_final_contacts(preview, center):
    path = trace((0, 0, 800, 400), 20, (100, 200), [center], (1, 0), preview=preview)
    assert path[0].kind == "ball"
