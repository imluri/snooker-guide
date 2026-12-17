"""Exercise the desktop workflow without capturing or displaying a desktop."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from snooker_guide.app import Editor
from snooker_guide.capture import Region
from snooker_guide.model import demo
from snooker_guide.selection import Selection


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def sample():
    frame = np.full((500, 900, 3), 12, np.uint8)
    frame[50:450, 50:850] = (35, 105, 42)
    cv2.circle(frame, (670, 250), 14, (235, 237, 232), -1)
    cv2.circle(frame, (450, 250), 14, (20, 20, 230), -1)
    cv2.circle(frame, (250, 250), 14, (210, 20, 24), -1)
    cv2.line(frame, (653, 250), (484, 250), (249, 249, 249), 3)
    return frame


def test_demo():
    shot = demo()
    path = shot.path(6, 1)
    assert [seg.target for seg in path] == [0, 1, 2, None]
    assert path[-1].kind == "pocket"
    assert shot.path(0, 1) == path[:1]


def test_open_adjust_reset_and_return_to_demo(app, tmp_path):
    editor = Editor()
    path = tmp_path / "table-é.png"
    cv2.imencode(".png", sample())[1].tofile(path)
    editor.load(path)
    assert editor.bounds == (50, 50, 850, 450)
    assert len(editor.canvas.shot.balls) == 2
    assert editor.canvas.path[-1].stage == 2
    assert not editor.grab().isNull()
    editor.contacts.set(1)
    assert editor.canvas.path[-1].stage == 1
    editor.nudge(90)
    assert editor.canvas.path[0].kind == "rail"
    editor.reset()
    assert editor.canvas.path[0].kind == "ball"
    editor.show_demo()
    assert editor.canvas.image.isNull() and editor.region is None
    editor.close()


def test_corrections_and_manual_aim():
    shot = demo()
    shot.edit((50, 80), cue=False)
    assert shot.balls[-1] == (50, 80)
    shot.edit((55, 80), cue=False)
    assert len(shot.balls) == 8
    shot.edit((155, 137), cue=True)
    assert shot.cue == (157, 137)
    assert len(shot.balls) == 7 and not shot.path(3, 1)
    shot.aim((200, 137))
    assert shot.path(3, 1)


def test_adjustable_bank_angle_in_editor(app):
    editor = Editor()
    editor.canvas.shot.balls.clear()
    editor.canvas.shot.aim((400, 490))
    editor.refresh()
    assert editor.rail.display.text() == "76%"
    bank = editor.canvas.path
    editor.rail.set(100)
    assert editor.rail.display.text() == "100%"
    assert editor.canvas.path[0] == bank[0]
    assert editor.canvas.path[1].end != bank[1].end
    assert editor.canvas.path == editor.canvas.shot.path(4, 1)
    editor.close()


def test_negative_monitor_origin_and_fractional_scaling():
    monitor = dict(left=-1920, top=0, width=1920, height=1080)

    class Screen:
        def geometry(self):
            return QRect(-1920, 0, 1536, 864)

    region = Region.create(monitor, Screen(), (120, 100, 1720, 900))
    assert region.box == (-1800, 100, -200, 900)
    assert region.rect == QRectF(96, 80, 1280, 640)


@pytest.mark.parametrize("key,live", [(Qt.Key.Key_Space, False), (Qt.Key.Key_Return, True)])
def test_selection_keys(app, key, live):
    dialog = Selection(app.primaryScreen(), sample(), None, True)
    assert not dialog.valid()
    dialog.bounds = 50, 50, 850, 450
    dialog.refresh()
    assert dialog.valid()
    QTest.keyClick(dialog, key)
    assert dialog.result() == 1 and dialog.live == live


def test_adjust_only_one_corner(app):
    dialog = Selection(app.primaryScreen(), sample(), (50, 50, 850, 450), True)
    old = dialog.corners
    area = dialog.target()
    start = (area.topLeft() + QPointF(*old[0]) * (area.width()/900)).toPoint()
    end = start + QPoint(13, 6)
    QTest.mousePress(dialog, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(dialog, end)
    QTest.mouseRelease(dialog, Qt.MouseButton.LeftButton, pos=end)
    assert dialog.corners[0] != old[0]
    assert dialog.corners[1:] == old[1:]
    assert dialog.valid()


def test_cue_correction_seeds_next_live_session(app):
    editor = Editor()
    editor.use_image(sample(), (50, 50, 850, 450), "Frozen frame")
    editor.region = object()
    editor.grab()
    point = editor.canvas.area().center() + QPointF(35, 68)
    QTest.mouseClick(editor.canvas, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ShiftModifier, point.toPoint())
    assert editor.anchor is not None and editor.anchor == editor.canvas.shot.cue
    editor.reset()
    assert editor.anchor is None
    editor.close()
