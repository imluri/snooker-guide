"""A visible stick is a separate observation from the game's white line."""

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.vision import detect


CUE = (456, 228)
WOOD = (153, 166, 201)


def table(marker=None, *, line=False):
    frame = np.full((456, 912, 3), (38, 87, 42), np.uint8)
    if marker:
        if line:
            cv.line(frame, CUE, marker, (255, 255, 255), 2, cv.LINE_AA)
        cv.circle(frame, marker, 16, (239, 246, 239), -1, cv.LINE_AA)
    cv.circle(frame, CUE, 16, (235, 226, 231), -1, cv.LINE_AA)
    return frame


def shaft(frame, angle, start=21, cue=CUE):
    aim = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    a, b = (tuple(np.rint(cue - d * aim).astype(int)) for d in (start, 194))
    cv.line(frame, a, b, WOOD, 5, cv.LINE_AA)
    return aim


def combined(frame, **kwargs):
    return detect(frame, game_line=True, cue_stick=True, **kwargs)


@pytest.mark.parametrize("angle", [0, 47, 90, 185, 318])
def test_measure_wood_only_when_enabled(angle):
    frame = table()
    aim = shaft(frame, angle)
    assert detect(frame, cue_stick=True) == detect(frame)
    assert detect(frame).stick is None
    assert detect(frame, game_line=True).stick is None
    result = combined(frame)
    assert result.direction is None
    assert result.stick == pytest.approx(aim, abs=0.015)


@pytest.mark.parametrize("line", [False, True])
def test_brighter_preview_never_supplies_the_stick_angle(line):
    marker = (220, 228)
    frame = table(marker, line=line)
    aim = shaft(frame, 177)
    result = combined(frame, preferred_cue=marker)
    assert result.cue == pytest.approx(CUE, abs=1)
    assert result.stick == pytest.approx(aim, abs=0.015)
    if line:
        assert result.direction == pytest.approx((-1, 0), abs=0.005)
    else:
        assert result.direction is None


@pytest.mark.parametrize("gap", [4, 34])
def test_close_contact_with_a_target_and_a_partly_obscured_stick(gap):
    frame = table((456 - gap, 228))
    cv.circle(frame, (424 - gap, 228), 16, (52, 35, 120), -1, cv.LINE_AA)
    cv.circle(frame, (536, 229), 16, (13, 13, 13), -1, cv.LINE_AA)
    shaft(frame, 180)
    assert combined(frame).stick == pytest.approx((-1, 0), abs=0.015)


def test_a_pale_tip_can_join_the_wood_to_the_cue():
    frame = table()
    shaft(frame, 180, start=36)
    cv.line(frame, (477, 228), (492, 228), (220, 210, 225), 5, cv.LINE_AA)
    assert combined(frame).stick == pytest.approx((-1, 0), abs=0.015)


def test_retracted_shaft_is_not_a_fresh_observation():
    frame = table()
    shaft(frame, 180, start=40)
    assert detect(frame).direction is not None
    assert combined(frame).stick is None


def test_competing_shafts_at_the_cue_or_on_opposite_discs():
    frame = table()
    shaft(frame, 90)
    shaft(frame, 180)
    assert combined(frame).stick is None
    marker = (224, 228)
    frame = table(marker)
    shaft(frame, 180)
    shaft(frame, 0, cue=marker)
    assert combined(frame).stick is None


def test_two_whites_and_a_wood_colored_object_are_insufficient():
    frame = table((224, 228))
    cv.circle(frame, (488, 228), 16, WOOD, -1, cv.LINE_AA)
    result = combined(frame)
    assert len(result.whites) == 2
    assert len(result.balls) == 1
    assert result.direction is result.stick is None
