import cv2
import numpy as np
import pytest

from snooker_guide.tracking import CueTracker


def frame(circles):
    image = np.full((399, 798, 3), (42, 96, 35), np.uint8)
    if len(circles) == 2:
        cv2.line(image, circles[0], circles[1], (250, 250, 250), 3)
    for circle in circles:
        cv2.circle(image, circle, 14, (234, 234, 234), -1)
    return image


def test_stable_position_wins_while_marker_moves():
    tracker = CueTracker()
    cue = (160, 130)
    tracker.read(frame([cue]), 14)
    for y in (120, 155, 195, 210, 260):
        result = tracker.read(frame([cue, (620, y)]), 14)
        assert result.cue == pytest.approx(cue, abs=1)
        assert result.direction[0] > 0


def test_correction_follows_the_real_ball_and_expires():
    real = (633, 200)
    image = frame([(230, 200), real])
    cv2.line(image, (210, 200), (5, 200), (158, 171, 202), 4)
    tracker = CueTracker(real)
    result = tracker.read(image, 14)
    assert result.cue == pytest.approx(real, abs=1)
    assert result.direction == pytest.approx((-1, 0), abs=.01)
    for _ in range(3):
        after = tracker.read(frame([(110, 202)]), 14)
        assert after.cue == pytest.approx((110, 202), abs=1)
    assert tracker.anchor is None
    assert tracker.read(frame([]), 14).cue is None
