"""Live aim decisions from screen observations, without a mouse or running game."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF

from snooker_guide.capture import Region
from snooker_guide.model import Shot
from snooker_guide.projection import TableView
from snooker_guide.tracking import CueTracker, LiveAim

POWER = (1000, 180)
TABLE = (300, 120)
LOCK = Shot((800, 400), 14, (640, 200), [(300, 200), (500, 80)], (-1, 0))
DROP = replace(LOCK, direction=None)


def read(tracker, shot, at, cursor=POWER, *, pointer=False, now=None):
    return tracker.resolve(shot, cursor, pointer=pointer, captured=at,
                           now=at if now is None else now)


def test_projected_quad_excludes_controls_and_corners_of_capture_box():
    view = TableView(((120, 50), (880, 50), (915, 450), (85, 450)))
    # A 125% DPI monitor, with the cursor in local logical coordinates.
    region = Region(view.bounds, QRectF(68, 40, 664, 320), view)
    shot = replace(DROP, size=view.size)
    tracker = LiveAim()
    for point in (QPointF(780, 220), QPointF(71, 50), QPointF(729, 52)):
        result, mode = read(tracker, shot, 1, region.table_point(point))
        assert mode == "waiting"
        assert result.direction is None
    result, mode = read(tracker, shot, 2, region.table_point(QPointF(400, 180)))
    assert mode == "pointer"
    assert result.direction is not None


@pytest.mark.parametrize("cursor", [(-1, 100), (300, -1), (800, 100), (300, 400), POWER])
def test_off_table_without_a_lock_never_invents_a_pointer_aim(cursor):
    result, mode = read(LiveAim(), DROP, 1, cursor)
    assert mode == "waiting"
    assert result.path(4, 1) == []


def test_drag_holds_latest_auto_direction_while_marker_disappears():
    tracker = LiveAim()
    assert read(tracker, LOCK, 1, TABLE)[1] == "auto"
    adjusted = replace(LOCK, direction=(-0.98, 0.2))
    assert read(tracker, adjusted, 1.1)[0].direction == adjusted.direction
    # A crossing cursor can still use the existing on-table fallback, but
    # this temporary pointer direction must never become an automatic lock.
    assert read(tracker, DROP, 1.15, TABLE)[1] == "pointer"
    jitter = replace(DROP, cue=(642, 200), balls=[(501, 79), (298, 201)])
    for at, y in [(1.2, 330), (1.75, 299), (2.25, 150), (3, 45)]:
        result, mode = read(tracker, jitter, at, (950, y))
        assert mode == "held"
        assert result.direction == adjusted.direction
    assert jitter.direction is None
    assert read(tracker, LOCK, 3.1) == (LOCK, "auto")


def test_manual_pointer_is_deliberate_even_off_table_and_clears_lock():
    tracker = LiveAim()
    source = replace(LOCK, warning=(328, 200))
    read(tracker, source, 1)
    result, mode = read(tracker, source, 1.1, pointer=True)
    assert mode == "pointer"
    assert result.direction == (360, -20)
    assert result.warning is None
    assert source.direction == (-1, 0) and source.warning == (328, 200)
    assert read(tracker, DROP, 1.2)[0].direction is None


def test_repaints_and_held_frames_cannot_extend_a_lock():
    tracker = LiveAim()
    read(tracker, LOCK, 1)
    assert read(tracker, LOCK, 1, now=1.5)[1] == "auto"
    assert read(tracker, DROP, 2.5)[1] == "held"
    assert read(tracker, DROP, 3.8)[1] == "held"
    assert read(tracker, DROP, 8.9)[1] == "held"
    assert read(tracker, DROP, 9.1)[1] == "waiting"


def test_frozen_capture_loses_lock_even_before_power_drag_timeout():
    tracker = LiveAim()
    read(tracker, LOCK, 1)
    assert read(tracker, LOCK, 1, now=2)[0].direction is None
    assert read(tracker, DROP, 2.1)[1] == "waiting"


def test_shaft_only_during_long_draw_back_preserves_marker_rail_contact():
    tracker = LiveAim()
    marker = Shot((1292, 646), 22, (412, 340), [], (0.322, -0.947), marker=(520, 22))
    shaft = replace(marker, direction=(0.370, -0.929), marker=None)
    impact = marker.path(0, 0)[0].end
    assert shaft.path(0, 0)[0].end[0] - impact[0] > 16
    read(tracker, marker, 1, TABLE)
    for frame in range(1, 24 * 6 + 1):
        current = shaft if frame % 5 else replace(shaft, direction=None)
        result, source = read(tracker, current, 1 + frame / 24, (1520, 500 - 2 * frame))
        assert source == "held"
        assert result.path(0, 0)[0].end == pytest.approx(impact)
    # A fresh destination is more reliable than the old direction.
    fresh = replace(shaft, marker=(539, 22))
    assert read(tracker, fresh, 7.1) == (fresh, "auto")


def test_shaft_aim_still_updates_on_table_or_without_a_marker_lock():
    tracker = LiveAim()
    newer = replace(LOCK, direction=(-0.99, 0.04))
    read(tracker, replace(LOCK, marker=(328, 200)), 1)
    assert read(tracker, newer, 1.1, TABLE) == (newer, "auto")
    assert read(tracker, LOCK, 1.2) == (LOCK, "auto")


@pytest.mark.parametrize("changed", [
    replace(DROP, cue=None),
    replace(DROP, cue=(624, 200)),
    replace(DROP, balls=[(310, 200), (500, 80)]),
    replace(DROP, balls=[(500, 80)]),
    replace(DROP, balls=[*DROP.balls, (490, 235)]),
    replace(DROP, radius=18),
])
def test_lost_or_moving_balls_drop_aim_immediately(changed):
    tracker = LiveAim()
    read(tracker, LOCK, 1)
    assert read(tracker, changed, 1.05)[0].direction is None
    assert read(tracker, DROP, 1.15)[0].direction is None


def test_slow_cue_motion_cannot_accumulate_as_jitter():
    tracker = LiveAim()
    read(tracker, LOCK, 0)
    assert read(tracker, replace(DROP, cue=(642, 200)), 0.05)[1] == "held"
    assert read(tracker, replace(DROP, cue=(644, 200)), 0.10)[1] == "waiting"


def test_transient_marker_during_shot_cannot_immediately_relock():
    tracker = LiveAim()
    read(tracker, LOCK, 1)
    for at, x in [(1.04, 600), (1.10, 410), (1.16, 328)]:
        moving = replace(LOCK, cue=(x, 200), direction=(1, 0))
        assert read(tracker, moving, at)[0].direction is None
    assert read(tracker, replace(moving, direction=None), 1.5)[1] == "waiting"
    assert read(tracker, moving, 1.55)[1] == "auto"


def test_marker_left_after_cue_disappears_cannot_relock():
    tracker = LiveAim()
    read(tracker, LOCK, 1)
    assert read(tracker, replace(DROP, cue=None), 1.05)[1] == "missing"
    marker = replace(LOCK, cue=(328, 200), direction=(1, 0))
    assert read(tracker, marker, 1.1)[0].direction is None
    assert read(tracker, replace(marker, direction=None), 1.35)[1] == "waiting"


def test_red_marker_reclassified_as_extra_ball_does_not_intercept_shot():
    tracker = LiveAim()
    read(tracker, replace(LOCK, warning=(328, 200)), 1)
    result, mode = read(tracker, replace(DROP, balls=[(329, 201), *DROP.balls]), 1.1)
    assert mode == "held"
    assert result.balls == DROP.balls
    assert result.warning == (328, 200)
    assert result.path(3, 1)[0].end == pytest.approx((328, 200))
    # If a real ball moved, never hide it just because a marker was nearby.
    moved = replace(DROP, balls=[(329, 201), (300, 190), (500, 80)])
    assert read(tracker, moved, 1.2) == (moved, "waiting")


def test_inferred_warning_never_renews_itself():
    tracker = LiveAim()
    read(tracker, replace(LOCK, warning=(328, 200)), 1)
    extra = replace(LOCK, balls=[(329, 201), *LOCK.balls])
    assert read(tracker, extra, 2)[0].warning == (328, 200)
    assert read(tracker, extra, 3.9)[0].warning == (328, 200)
    result, _ = read(tracker, extra, 9.1)
    assert result.warning is None
    assert result.balls == extra.balls


def test_screen_capture_sequence_with_retracted_shaft_and_no_line():
    frame = np.full((400, 800, 3), (40, 96, 43), np.uint8)
    cv2.circle(frame, (640, 200), 14, (242, 226, 234), -1)
    cv2.circle(frame, (300, 200), 14, (26, 42, 210), -1)
    aiming = frame.copy()
    cv2.circle(aiming, (328, 200), 14, (214, 225, 218), -1)
    cv2.line(aiming, (332, 200), (626, 200), (248, 248, 248), 2)
    cv2.line(aiming, (659, 200), (790, 200), (153, 166, 201), 4)
    detector, tracker = CueTracker(), LiveAim()
    observation = detector.read(aiming, 14)
    first = Shot.from_detection((800, 400), observation)
    second = Shot.from_detection((800, 400), detector.read(frame, 14))
    assert second.direction is None
    assert read(tracker, first, 10, TABLE)[1] == "auto"
    result, mode = read(tracker, second, 10.6, POWER)
    assert mode == "held"
    assert result.direction == pytest.approx((-1, 0), abs=0.01)
