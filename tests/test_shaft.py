"""Aim from the visible stick during very short contacts."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.projection import TableView
from snooker_guide.vision import detect


def test_covered_cue_and_stick_crossing_another_ball():
    frame = np.full((1080, 1920, 3), (40, 82, 42), np.uint8)
    cv.circle(frame, (463, 570), 22, (43, 27, 90), -1, cv.LINE_AA)
    cv.circle(frame, (611, 542), 22, (7, 7, 7), -1, cv.LINE_AA)
    cv.circle(frame, (532, 505), 22, (68, 140, 13), -1, cv.LINE_AA)
    cv.line(frame, (439, 577), (328, 608), (255, 255, 255), 4, cv.LINE_AA)
    cv.circle(frame, (510, 558), 22, (239, 224, 234), -1, cv.LINE_AA)
    cv.circle(frame, (504, 559), 22, (219, 226, 219), -1, cv.LINE_AA)
    cv.line(frame, (536, 550), (916, 445), (153, 166, 201), 6, cv.LINE_AA)
    cv.line(frame, (916, 445), (1128, 386), (61, 39, 53), 16, cv.LINE_AA)
    view = TableView(((323.5, 226), (1596.5, 226), (1615, 864), (304.8, 864)))
    result = detect(view.extract(frame))
    assert len(result.whites) == 1
    assert len(result.balls) == 3
    assert dist(result.direction, (-0.964, 0.262)) < 0.02


@pytest.mark.parametrize("angle", [0, 47, 90, 185, 318])
def test_stick_points_back_from_cue(angle):
    frame = np.full((456, 912, 3), (38, 87, 42), np.uint8)
    cue = (456, 228)
    shaft = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    start, end = (tuple(np.rint(cue + d * shaft).astype(int)) for d in (22, 189))
    cv.circle(frame, cue, 16, (235, 226, 231), -1, cv.LINE_AA)
    cv.line(frame, start, end, (145, 170, 202), 5, cv.LINE_AA)
    assert detect(frame).direction == pytest.approx(-shaft, abs=0.015)


def test_remote_and_short_features_do_not_create_an_aim():
    frame = np.full((456, 912, 3), (38, 87, 42), np.uint8)
    cv.circle(frame, (456, 228), 16, (235, 226, 231), -1, cv.LINE_AA)
    cv.line(frame, (478, 228), (508, 228), (145, 170, 202), 5, cv.LINE_AA)
    cv.line(frame, (378, 228), (197, 228), (145, 170, 202), 5, cv.LINE_AA)
    cv.line(frame, (456, 290), (456, 434), (250, 250, 250), 3, cv.LINE_AA)
    assert detect(frame).direction is None
