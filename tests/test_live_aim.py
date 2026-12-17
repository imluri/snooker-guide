"""Single-frame regressions for distinguishing a cue ball from its aim marker."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.vision import detect


def _draw_stick(frame, cue, aim):
    """A pale ferrule, a tan shaft and a dark grip, tapering toward the cue."""
    normal = np.array([-aim[1], aim[0]])
    start, width = 28, 3
    for end, new_width, color in [
        (48, 3, (220, 210, 225)),
        (424, 6, (155, 167, 199)),
        (528, 8, (62, 47, 62)),
    ]:
        a, b = cue - start * aim, cue - end * aim
        corners = [a + normal * width, a - normal * width,
                   b - normal * new_width, b + normal * new_width]
        cv.fillConvexPoly(frame, np.rint(corners).astype(np.int32), color, cv.LINE_AA)
        start, width = end, new_width


def _draw_cue(frame, center):
    # A shaded, slightly elliptical white ball has a pink cast at the edge.
    y, x = np.mgrid[-22:23, -23:24]
    disc = (x / 23) ** 2 + (y / 22) ** 2 <= 1
    shade = np.hypot((x[disc] - 4) / 23, y[disc] / 22) ** 3
    colors = (241, 233, 239) - shade[:, None] * (15, 29, 19)
    frame[center[1] + y[disc], center[0] + x[disc]] = np.rint(colors).astype(np.uint8)


@pytest.mark.parametrize(
    "cue, marker, nearby, brighter",
    [
        pytest.param((978, 314), (358, 314), None, False, id="long-break"),
        pytest.param((835, 25), (398, 25), None, True, id="along-rail"),
        pytest.param((1266, 320), (700, 320), None, True, id="stick-outside-crop"),
        pytest.param((774, 321), (457, 416), (774, 275), True, id="cue-next-to-red"),
        pytest.param((337, 155), (625, 480), (292, 155), True, id="diagonal"),
        pytest.param((621, 449), (621, 180), (667, 449), True, id="vertical"),
        pytest.param((702, 318), (635, 338), None, False, id="short-cut"),
        pytest.param((456, 285), (509, 326), (411, 285), True, id="short-bright-marker"),
    ],
)
def test_live_aim(cue, marker, nearby, brighter):
    frame = np.full((638, 1292, 3), (41, 83, 42), np.uint8)
    aim = np.subtract(marker, cue) / dist(cue, marker)
    _draw_stick(frame, cue, aim)
    target = tuple(np.rint(marker + 45 * aim).astype(int))
    cv.circle(frame, target, 22, (15, 188, 234), -1, cv.LINE_AA)
    if nearby:
        cv.circle(frame, nearby, 22, (27, 22, 198), -1, cv.LINE_AA)
    tint = (236, 243, 236) if brighter else (220, 227, 220)
    cv.ellipse(frame, marker, (23, 22), 0, 0, 360, tint, -1, cv.LINE_AA)
    # The aiming line crosses the near edge of the marker but not its center.
    end = tuple(np.rint(marker - 8 * aim).astype(int))
    cv.line(frame, cue, end, (253, 253, 253), 3, cv.LINE_AA)
    _draw_cue(frame, cue)

    result = detect(frame)
    assert result.cue == pytest.approx(cue, abs=2)
    assert result.direction is not None
    assert dist(result.direction, aim) < 0.026  # approximately 1.5 degrees
    assert len(result.balls) == (2 if nearby else 1)
    assert any(dist(ball, target) < 2 for ball in result.balls)
