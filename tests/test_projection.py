"""Check the full mapping used by the painter and pointer on a tilted table."""

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRect
from PySide6.QtGui import QImage, QPainter

from snooker_guide.capture import Region
from snooker_guide.projection import TableView, rectangle, valid
from snooker_guide.vision import detect

QUAD = ((104, 47), (888, 43), (912, 445), (78, 450))


def test_guide_and_pointer_round_trip():
    class Screen:
        def geometry(self):
            return QRect(-1000, 0, 800, 480)

    table = TableView(QUAD)
    monitor = dict(left=-1000, top=0, width=1000, height=600)
    region = Region.create(monitor, Screen(), table.bounds, table)
    assert region.box == (-922, 43, -88, 450)
    image = QImage(800, 480, QImage.Format.Format_RGB32)
    p = QPainter(image)
    region.apply(p)
    transform = p.worldTransform()
    p.end()
    for point, (x, y) in zip(rectangle((0, 0, *table.size)), QUAD):
        screen = transform.map(QPointF(*point))
        assert (screen.x(), screen.y()) == pytest.approx((x*.8, y*.8), abs=.001)
        assert region.table_point(screen) == pytest.approx(point, abs=.001)
    center = (339.1, 195.6)
    assert region.table_point(transform.map(QPointF(*center))) == pytest.approx(center)


def test_tilted_table_detection():
    view = TableView(QUAD)
    w, h = view.size
    felt = np.full((h, w, 3), (42, 107, 27), np.uint8)
    cv2.line(felt, (630, 200), (265, 200), (252, 252, 252), 3)
    cv2.line(felt, (649, 200), (808, 200), (141, 157, 182), 5)
    cv2.circle(felt, (630, 200), 14, (235, 223, 232), -1)
    cv2.circle(felt, (265, 200), 14, (242, 248, 242), -1)
    cv2.circle(felt, (236, 200), 14, (30, 20, 219), -1)
    transform = cv2.getPerspectiveTransform(np.float32(rectangle((0, 0, w, h))), np.float32(QUAD))
    screen = cv2.warpPerspective(felt, transform, (1000, 600))
    result = detect(view.extract(screen))
    assert result.cue == pytest.approx((630, 200), abs=1.5)
    assert result.direction == pytest.approx((-1, 0), abs=.01)
    assert len(result.balls) == 1


def test_handles_cannot_cross():
    a, b, c, d = QUAD
    assert valid(QUAD)
    assert not valid((a, c, b, d))
    with pytest.raises(ValueError):
        TableView((a, b, c, c))
