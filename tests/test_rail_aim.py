"""The center of a rendered ball can sit to one side of a projected aim line."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.physics import trace
from snooker_guide.projection import TableView
from snooker_guide.vision import detect


def near_rail(scale, line):
    frame = np.full((1080, 1920, 3), (40, 82, 42), np.uint8)
    for pt, axes, angle, color in [
        ((423, 254), (27, 22), 25, (240, 225, 236)),
        ((464, 409), (26, 22), 12, (214, 225, 217)),
        ((475, 451), (25, 22), 13, (44, 32, 116)),
    ]:
        cv.ellipse(frame, pt, axes, angle, 0, 360, color, -1, cv.LINE_AA)
    if line:
        cv.line(frame, *line, (255, 255, 255), 3, cv.LINE_AA)
    view = TableView(((323.5, 226), (1596.5, 226), (1615, 864), (304.8, 864)))
    return cv.resize(view.extract(frame), None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5])
def test_parallel_offset_still_hits_maroon_target(scale):
    crop = near_rail(scale, ((440, 276), (477, 414)))
    result = detect(crop)
    assert result.direction == pytest.approx((0.275, 0.961), abs=0.01)
    assert len(result.whites) == 2
    assert len(result.balls) == 1
    assert result.balls[0] == pytest.approx((159 * scale, 232 * scale), abs=2)
    path = trace((0, 0, crop.shape[1], crop.shape[0]), result.radius,
                 result.cue, result.balls, result.direction)
    assert path[0].target == 0
    marker = max(result.whites, key=lambda p: p[1])
    assert dist(path[0].end, marker) < 0.1 * result.radius


@pytest.mark.parametrize("line", [
    None,                       # Two disconnected white discs.
    ((440, 276), (459, 345)),   # Ends well before the marker.
    ((481, 473), (515, 602)),   # Leaves the maroon ball.
    ((440, 276), (464, 409)),   # The offsets disagree at the two ends.
])
def test_unrelated_lines_do_not_connect_the_discs(line):
    result = detect(near_rail(1, line))
    assert len(result.whites) == 2
    assert result.direction is None
