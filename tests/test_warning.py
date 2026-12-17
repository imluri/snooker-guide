"""A wrong-group preview is a flat red contact disc, unlike a red object ball."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.vision import detect


def warning_scene(*, target=(228, 230), guide_end=(268, 228), number=False,
                  shaded=False, offset=0):
    frame = np.full((456, 912, 3), (42, 82, 40), np.uint8)
    marker, cue = (260, 228 + offset), (540, 185)
    if target is not None:
        # The game draws a new line on the far side of the physical target.
        cv.line(frame, target, (121, 237), (248, 248, 248), 2, cv.LINE_AA)
        cv.circle(frame, target, 16, (35, 103, 214), -1, cv.LINE_AA)
    cv.circle(frame, marker, 16, (47, 71, 218), -1, cv.LINE_AA)
    if shaded:
        y, x = np.mgrid[-16:17, -16:17]
        disk = x**2 + y**2 <= 16**2
        shade = (x[disk] + y[disk])[:, None] * 2
        frame[y[disk] + marker[1], x[disk] + marker[0]] = (47, 71, 210) + shade
    if number:
        cv.circle(frame, (254, 225), 5, (242, 238, 245), -1)
        cv.putText(frame, "3", (252, 227), cv.FONT_HERSHEY_SIMPLEX, 0.17, (0, 0, 0))
    if guide_end is not None:
        cv.line(frame, cue, guide_end, (247, 247, 247), 2, cv.LINE_AA)
    cv.circle(frame, cue, 16, (239, 223, 234), -1, cv.LINE_AA)
    return frame


@pytest.mark.parametrize("flip", [False, True])
def test_red_contact_preview_is_separate_from_the_target(flip):
    frame = warning_scene()
    if flip:
        frame = cv.flip(frame, 1)
    result = detect(frame)
    expected = (651, 228) if flip else (260, 228)
    target = (683, 230) if flip else (228, 230)
    assert result.warning == pytest.approx(expected, abs=1)
    assert len(result.balls) == 1
    assert result.balls[0] == pytest.approx(target, abs=1)
    assert result.direction[0] == pytest.approx(0.988 if flip else -0.988, abs=0.01)


@pytest.mark.parametrize("options", [
    {"target": None},                 # Red ball in open space.
    {"target": (224, 200)},           # No tangent contact.
    {"target": (260, 260)},           # Neighbor at the side.
    {"guide_end": None},              # No visible aim.
    {"guide_end": (277, 226)},        # Line stops before the red face.
    {"guide_end": (241, 231)},        # Line passes through the disc.
    {"number": True},
    {"shaded": True},
    {"offset": 9},                    # Grazing contact on a shoulder.
])
def test_preserve_real_red_ball(options):
    result = detect(warning_scene(**options))
    assert result.warning is None
    expected = (260, 228 + options.get("offset", 0))
    assert any(dist(p, expected) < 2 for p in result.balls)


@pytest.mark.parametrize("end,warning", [(134, True), (140, False)])
def test_thin_guide_with_stick_requires_entry_into_red_marker(end, warning):
    frame = np.full((228, 456, 3), (42, 82, 40), np.uint8)
    cv.circle(frame, (114, 114), 8, (35, 103, 214), -1, cv.LINE_AA)
    cv.circle(frame, (130, 114), 8, (47, 71, 218), -1, cv.LINE_AA)
    cv.line(frame, (270, 114), (end, 114), (175, 180, 183), 1)
    cv.circle(frame, (270, 114), 8, (239, 223, 234), -1, cv.LINE_AA)
    cv.line(frame, (281, 114), (384, 114), (145, 170, 202), 2, cv.LINE_AA)
    result = detect(frame)
    assert result.direction == pytest.approx((-1, 0), abs=.01)
    assert (result.warning is not None) == warning
    assert len(result.balls) == (1 if warning else 2)
