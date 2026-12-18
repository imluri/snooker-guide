"""Game-line-only aiming across the editor, live reader and power pull."""

import os
from dataclasses import replace
from time import monotonic

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from snooker_guide.app import Editor
from snooker_guide.capture import Overlay, Region
from snooker_guide.model import Shot
from snooker_guide.tracking import LiveAim

TABLE = (800, 400)
LINE = Shot(TABLE, 14, (640, 200), [(300, 200)], (-1, 0), marker=(328, 200),
            object_guide=((300, 200), (-1, .04)))
FADED = replace(LINE, direction=None, marker=None, object_guide=None)


def read(aim, shot, t, cursor=(250, 120), age=0):
    return aim.resolve(shot, cursor, pointer=False, captured=t, now=t + age)


def test_power_pull_ignores_cursor_return_and_holds_complete_path_until_expiry():
    aim = LiveAim(game_line=True)
    assert read(aim, FADED, 0)[1] == "waiting"
    assert read(aim, LINE, 1) == (LINE, "game")
    jitter = replace(FADED, cue=(637, 200), balls=[(301, 202)])
    for t, cursor in [(1.1, (880, 50)), (9.83, (880, 350)), (10, (520, 300))]:
        shot, source = read(aim, jitter, t, cursor)
        assert source == "held"
        assert shot.path(4, 1, .76) == LINE.path(4, 1, .76)
    assert read(aim, jitter, 13.01) == (jitter, "waiting")


def test_new_visible_stroke_without_a_marker_supersedes_held_path():
    aim = LiveAim(game_line=True)
    read(aim, LINE, 1)
    read(aim, FADED, 2)
    turn = replace(FADED, direction=(-.8, .6))
    assert read(aim, turn, 3, (880, 320)) == (turn, "game")
    assert read(aim, FADED, 4) == (turn, "held")


def test_stick_tracks_turns_but_cannot_replace_or_renew_a_held_line():
    aim = LiveAim(game_line=True)
    stick = replace(FADED, direction=(-.99, .1), from_stick=True)
    turn = replace(stick, direction=(-.97, .24))
    assert read(aim, stick, 1) == (stick, "stick")
    assert read(aim, turn, 1.1) == (turn, "stick")
    assert read(aim, FADED, 1.2) == (turn, "held")
    assert read(aim, LINE, 2) == (LINE, "game")
    for t in (2.1, 3, 10.83, 13.9):
        assert read(aim, stick, t, (850, 370)) == (LINE, "held")
    assert read(aim, stick, 14.1) == (stick, "stick")
    assert read(aim, LINE, 14.2) == (LINE, "game")


def test_stick_only_frame_cannot_create_a_fake_marker_or_object_guide():
    from snooker_guide.vision import Detection

    result = Detection(LINE.cue, LINE.balls, LINE.radius, None,
                       (LINE.cue, LINE.marker), stick=(-1, 0))
    shot = Shot.from_detection(TABLE, result)
    assert shot.from_stick and shot.direction == (-1, 0)
    assert shot.marker is None and shot.object_guide is None
    shot.aim((420, 260))
    assert not shot.from_stick


@pytest.mark.parametrize("next_frame,age", [
    (replace(LINE, cue=(625, 200)), 0),
    (replace(LINE, balls=[(315, 200)]), 0),
    (replace(LINE, cue=None), 0),
    (LINE, 1),
])
def test_motion_missing_cue_or_stale_capture_cancels_hold(next_frame, age):
    aim = LiveAim(game_line=True)
    read(aim, LINE, 1)
    shot, source = read(aim, next_frame, 2, age=age)
    assert source in ("waiting", "missing")
    assert not shot.path(4, 1) and shot.object_guide is None
    assert read(aim, FADED, 3.1)[1] == "waiting"
    assert read(aim, LINE, 3.4)[1] == "game"


def test_warning_does_not_turn_into_a_new_ball_during_hold():
    aim = LiveAim(game_line=True)
    red = replace(LINE, warning=LINE.marker, marker=None)
    read(aim, red, 1)
    ghost = replace(FADED, balls=[*FADED.balls, red.warning])
    assert read(aim, ghost, 2) == (red, "held")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def frame(lines):
    image = np.full((400, 800, 3), (40, 104, 34), np.uint8)
    cv2.circle(image, (640, 200), 14, (230, 218, 226), -1)
    cv2.line(image, (658, 200), (799, 200), (151, 170, 199), 5)
    cv2.circle(image, (300, 200), 14, (11, 17, 224), -1)
    if lines:
        cv2.circle(image, (328, 200), 14, (222, 228, 222), -1)
        cv2.line(image, (620, 200), (334, 200), (250, 250, 250), 2)
        cv2.line(image, (284, 200), (200, 204), (250, 250, 250), 2)
    return image


def test_editor_switches_detection_and_preserves_manual_edits(app):
    editor = Editor()
    editor.use_image(frame(False), (0, 0, *TABLE), "Image")
    assert editor.aim_mode == "auto" and editor.canvas.path
    assert editor.cue_stick.isHidden()
    editor.game_line.click()
    assert not editor.cue_stick.isHidden() and editor.cue_stick.isChecked()
    assert editor.canvas.shot.from_stick and editor.source.text() == "Cue stick"
    editor.cue_stick.click()
    assert editor.aim_mode == "game" and not editor.canvas.path
    assert editor.source.text() == "Waiting for line"
    editor.cue_stick.click()
    assert editor.canvas.shot.from_stick and editor.canvas.path
    editor.use_image(frame(True), (0, 0, *TABLE), "Image")
    assert not editor.canvas.shot.from_stick
    assert editor.canvas.shot.object_guide is not None
    assert editor.canvas.path[1].end[1] > 208
    editor.nudge(5)
    manual = editor.canvas.shot.direction
    assert editor.canvas.shot.object_guide is None
    editor.pointer.click()
    assert editor.aim_mode == "pointer" and editor.canvas.shot.direction == manual
    assert editor.cue_stick.isHidden()
    editor.reset()
    assert editor.canvas.shot.object_guide is None
    editor.anchor = editor.canvas.shot.cue
    editor.game_line.setChecked(True)
    assert editor.anchor is not None and editor.canvas.shot.object_guide is not None
    editor.close()


@pytest.mark.parametrize("cue_stick", [True, False])
def test_overlay_paints_line_then_holds_it_while_only_stick_remains(app, monkeypatch, cue_stick):
    screen = app.primaryScreen()
    monitor = dict(left=0, top=0, width=800, height=400)
    region = Region.create(monitor, screen, (0, 0, *TABLE))
    overlay = Overlay(screen, region, 14, contacts=4, bounces=1, marks=False,
                      numbers=True, mode="game", cue_stick=cue_stick)
    # Render synthetic captures without starting a screen reader or hotkey.
    monkeypatch.setattr("snooker_guide.capture.QCursor", None)
    for visible in (True, False):
        image = frame(visible)
        shot = overlay.reader.tracker.shot(image, 14)
        assert (shot.direction is not None) == (visible or cue_stick)
        assert shot.from_stick == (cue_stick and not visible)
        overlay.reader.latest = image, shot, monotonic()
        assert not overlay.grab().isNull()
        _, displayed, pointer = overlay.current
        assert not pointer and not displayed.from_stick and displayed.object_guide is not None
        assert displayed.path(4, 1)[1].end[1] > 208
    overlay.close()
