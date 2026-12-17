"""Cushion response and a tilted, right-rail single-player calibration shot."""

from math import dist

import cv2 as cv
import numpy as np
import pytest
from PySide6.QtCore import QPointF

from snooker_guide.model import Shot
from snooker_guide.physics import trace
from snooker_guide.projection import TableView
from snooker_guide.vision import detect


@pytest.mark.parametrize("response", [0, -1, 1.1, float("nan")])
def test_invalid_response_does_not_produce_a_ray(response):
    assert not trace((0, 0, 400, 200), 10, (40, 80), [], (1, -1), rail_response=response)


@pytest.mark.parametrize("transpose", [False, True])
def test_bank_transfers_to_object_at_correct_distance(transpose):
    # The ray hits the top at x=110. With 75% response it then moves
    # by (4,3) for each 5px travelled. A second test swaps the two axes.
    def point(x, y):
        return (y, x) if transpose else (x, y)

    path = trace((0, 0, *point(400, 200)), 10, point(40, 80), [point(230, 100)],
                 point(1, -1), rail_response=.75)
    assert path[0].end == pytest.approx(point(110, 10))
    assert path[1].target == 0
    assert path[1].end == pytest.approx(point(214, 88))
    assert dist(path[1].end, path[2].start) == pytest.approx(20)


def test_multiple_rails_scale_only_the_normal_component():
    path = trace((0, 0, 400, 200), 10, (300, 100), [], (4, -1),
                 max_bounces=2, rail_response=.5)
    assert path[0].end == pytest.approx((390, 77.5))
    assert path[1].end == pytest.approx((255, 10))
    assert path[2].end == pytest.approx((10, 71.25))


@pytest.mark.parametrize("scale", [.5, 1, 1.5])
def test_right_bank_with_clipped_marker(scale):
    # Reconstruct the observed landmarks using only synthetic pixels.
    frame = np.full((1080, 1920, 3), (40, 85, 42), np.uint8)
    cv.line(frame, (1267, 544), (903, 602), (148, 160, 198), 8, cv.LINE_AA)
    cv.ellipse(frame, (1292, 540), (24, 22), 0, 0, 360, (240, 225, 236), -1, cv.LINE_AA)
    cv.ellipse(frame, (1601, 491), (28, 22), -5, 0, 360, (214, 225, 217), -1, cv.LINE_AA)
    cv.line(frame, (1316, 536), (1585, 494), (255, 255, 255), 3, cv.LINE_AA)
    view = TableView(((323.5, 226), (1596.5, 226), (1615, 864), (304.8, 864)))
    crop = cv.resize(view.extract(frame), None, fx=scale, fy=scale)
    shot = Shot.from_detection(crop.shape[1::-1], detect(crop))
    assert not shot.balls

    def screen(point):
        p = view.to_screen.map(QPointF(*point) / scale)
        return np.array([p.x(), p.y()]) + view.bounds[:2]

    path = shot.path(4, 1, .76)
    assert [s.kind for s in path] == ["rail", "rail"]
    assert dist(screen(path[0].start), (1292, 540)) < 3
    assert dist(screen(path[0].end), (1582, 494)) < 5
    # Distance to the line, not predicted stopping distance. The model
    # knows nothing about shot power, friction or a possible second bounce.
    def error(segment):
        a, b = screen(segment.start), screen(segment.end)
        unit = (b - a) / dist(a, b)
        return abs(np.dot((423, 254) - a, (-unit[1], unit[0])))

    assert error(path[1]) < 15
    assert error(shot.path(4, 1, 1)[1]) > 40
