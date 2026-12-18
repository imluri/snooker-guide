"""Game-line mode measures a visible stroke, never the stick or two discs alone."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.vision import detect


CUE = (618, 244)
MARKER = (258, 184)
WHITE = (250, 250, 250)


def table():
    return np.full((456, 912, 3), (38, 91, 43), np.uint8)


def disc(frame, point=CUE, color=(238, 224, 234)):
    cv.circle(frame, point, 16, color, -1, cv.LINE_AA)


def shaft(frame, color=(150, 172, 202)):
    cv.line(frame, (640, 248), (874, 287), color, 4, cv.LINE_AA)


@pytest.mark.parametrize("marker", [None, MARKER])
def test_game_line_does_not_aim_along_a_stick_or_a_pair_of_discs(marker):
    frame = table()
    disc(frame)
    shaft(frame)
    if marker:
        disc(frame, marker, (218, 228, 218))
    assert detect(frame).direction is not None
    strict = detect(frame, game_line=True)
    assert strict.cue == pytest.approx(CUE, abs=1)
    assert strict.direction is None


@pytest.mark.parametrize("color", [(194, 211, 241), (224, 228, 245), (179, 151, 209)])
def test_pale_wood_cannot_masquerade_as_a_stroke(color):
    frame = table()
    disc(frame)
    shaft(frame, color)
    assert detect(frame, game_line=True).direction is None


@pytest.mark.parametrize("marker", [False, True])
def test_measure_stroke_even_if_marker_center_is_slightly_offset(marker):
    frame = table()
    cv.line(frame, CUE, MARKER, WHITE, 2, cv.LINE_AA)
    disc(frame)
    if marker:
        disc(frame, (258, 189), (218, 228, 218))
    expected = np.subtract(MARKER, CUE) / dist(CUE, MARKER)
    result = detect(frame, game_line=True)
    assert result.direction == pytest.approx(expected, abs=0.004)


@pytest.mark.parametrize("start,end", [
    ((488, 222), MARKER),  # Missing near end.
    (CUE, (428, 212)),     # Missing far end.
    ((221, 178), (78, 154)),  # Only a target's outgoing line.
])
def test_two_whites_require_one_connected_stroke(start, end):
    frame = table()
    cv.line(frame, start, end, WHITE, 2, cv.LINE_AA)
    disc(frame)
    disc(frame, MARKER, (221, 227, 221))
    disc(frame, (226, 179), (27, 41, 214))
    shaft(frame)
    assert detect(frame, game_line=True).direction is None


def test_no_marker_and_outgoing_object_line_do_not_create_a_cue_guide():
    frame = table()
    cv.line(frame, (584, 244), (310, 244), WHITE, 2, cv.LINE_AA)
    disc(frame, (584, 244), (38, 104, 218))
    disc(frame)
    assert detect(frame, game_line=True).direction is None


def test_red_marker_with_a_second_line_on_far_side_of_object():
    frame = table()
    target = (226, 184)
    cv.line(frame, target, (64, 184), WHITE, 2, cv.LINE_AA)
    disc(frame, target, (31, 103, 215))
    disc(frame, MARKER, (47, 71, 218))
    cv.line(frame, CUE, (264, 185), WHITE, 2, cv.LINE_AA)
    disc(frame)
    result = detect(frame, game_line=True)
    assert result.warning == pytest.approx(MARKER, abs=1)
    assert result.direction == pytest.approx(np.subtract(MARKER, CUE) / dist(CUE, MARKER), abs=.01)
    assert len(result.balls) == 1
    assert result.balls[0] == pytest.approx(target, abs=1)


def test_short_diagonal_guide_uses_visible_pixels():
    frame = np.full((638, 1292, 3), (41, 83, 42), np.uint8)
    cue, marker = (702, 318), (635, 338)
    cv.circle(frame, cue, 22, (239, 224, 231), -1, cv.LINE_AA)
    cv.circle(frame, marker, 22, (219, 226, 218), -1, cv.LINE_AA)
    assert detect(frame, game_line=True).direction is None
    cv.line(frame, cue, marker, WHITE, 3, cv.LINE_AA)
    result = detect(frame, game_line=True)
    assert result.direction == pytest.approx(np.subtract(marker, cue) / dist(cue, marker), abs=.035)


def test_tilted_rail_can_displace_both_centers_from_the_stroke():
    frame = table()
    for point, color in [((96, 19), (238, 224, 234)), ((129, 145), (218, 228, 218))]:
        cv.ellipse(frame, point, (19, 16), 14, 0, 360, color, -1, cv.LINE_AA)
    start, end = (106, 19), (139, 145)
    cv.line(frame, start, end, WHITE, 2, cv.LINE_AA)
    result = detect(frame, game_line=True)
    assert result.direction == pytest.approx(np.subtract(end, start) / dist(start, end), abs=.01)


def test_white_noise_and_opposing_lines_do_not_supply_an_angle():
    frame = table()
    disc(frame)
    for x in range(410, 600, 9):
        cv.circle(frame, (x, 244), 1, WHITE, -1)
    assert detect(frame, game_line=True).direction is None
    cv.line(frame, (340, 244), (751, 244), WHITE, 2)
    assert detect(frame, game_line=True).direction is None
