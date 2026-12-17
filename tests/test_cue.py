"""The illuminated end of an aim guide is not necessarily the real ball."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.vision import detect


def pair(cue, marker, stick=None, cue_color=(198, 198, 198), ghost_color=(252, 252, 252)):
    frame = np.full((456, 912, 3), (38, 91, 43), np.uint8)
    aim = np.subtract(marker, cue) / dist(cue, marker)
    if stick is not None:
        start = tuple(np.rint(cue - 21 * aim).astype(int))
        end = tuple(np.rint(cue - 165 * aim).astype(int))
        cv.line(frame, start, end, stick, 5, cv.LINE_AA)
    cv.line(frame, cue, marker, (251, 251, 251), 2, cv.LINE_AA)
    cv.circle(frame, cue, 16, cue_color, -1, cv.LINE_AA)
    cv.circle(frame, marker, 16, ghost_color, -1, cv.LINE_AA)
    return frame, aim


@pytest.mark.parametrize("stick", [(22, 24, 24), (171, 137, 203), (122, 164, 198)])
@pytest.mark.parametrize("marker", [(512, 144), (178, 243), (331, 358)])
def test_stick_overrides_bright_marker_and_stale_history(stick, marker):
    cue = (331, 216)
    frame, aim = pair(cue, marker, stick)
    result = detect(frame, preferred_cue=marker)
    assert result.cue == pytest.approx(cue, abs=1)
    assert result.direction == pytest.approx(aim, abs=0.015)
    assert len(result.whites) == 2
    assert any(dist(p, marker) < 1 for p in result.whites)
    assert result.balls == []


def test_partial_overlap_keeps_physical_cue_and_aim():
    cue = (300, 210)
    frame, aim = pair(cue, (320, 225), (135, 150, 199))
    result = detect(frame)
    assert result.cue == pytest.approx(cue, abs=1)
    assert result.direction == pytest.approx(aim, abs=0.035)
    assert len(result.whites) == 2


def test_color_distinguishes_cue_on_rail_without_visible_stick():
    cue = (17, 160)
    frame, aim = pair(cue, (498, 160), cue_color=(227, 215, 224), ghost_color=(242, 249, 242))
    result = detect(frame)
    assert result.cue == pytest.approx(cue, abs=1)
    assert result.direction == pytest.approx(aim, abs=0.01)


def test_history_only_breaks_ties_for_current_white_candidates():
    a, b = (301, 250), (518, 250)
    frame, _ = pair(a, b, cue_color=(244, 244, 244), ghost_color=(244, 244, 244))
    assert detect(frame, preferred_cue=(305, 252)).cue == pytest.approx(a, abs=1)
    assert detect(frame, preferred_cue=(512, 248)).cue == pytest.approx(b, abs=1)
    frame[:] = (38, 91, 43)
    result = detect(frame, preferred_cue=a)
    assert result.cue is result.direction is None
    assert result.whites == ()
