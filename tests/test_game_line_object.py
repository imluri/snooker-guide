"""Only a distinct stroke on the first struck ball may refine a combination."""

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.game_line import object_guide
from snooker_guide.model import Shot
from snooker_guide.physics import trace

WHITE = (255, 255, 255)


def cut(r=20):
    cue, ghost, target = (4 * r, 9 * r), (12 * r, 9 * r), (13.6 * r, 10.2 * r)
    shot = Shot((36 * r, 18 * r), r, cue, [target], (1, 0), marker=ghost)
    frame = np.full((18 * r, 36 * r, 3), (32, 102, 40), np.uint8)
    cv.line(frame, cue, ghost, WHITE, r // 8 + 1)
    cv.circle(frame, ghost, r, WHITE, -1)
    cv.circle(frame, tuple(map(round, target)), r, (20, 20, 145), -1)
    return frame, shot


@pytest.mark.parametrize("r", [10, 20, 30])
@pytest.mark.parametrize("preview", ["marker", "warning", None])
def test_cut_reads_outgoing_stroke_at_different_scales(r, preview):
    frame, shot = cut(r)
    if preview == "warning":
        shot.warning = shot.marker
    if preview != "marker":
        shot.marker = None
    # A small correction to the nominal (0.8, 0.6) normal.
    x, y = shot.balls[0]
    cv.line(frame, (round(x), round(y)), (round(x + 5.2 * r), round(y + 3 * r)),
            WHITE, r // 10)
    center, direction = object_guide(frame, shot)
    assert center == shot.balls[0]
    assert direction == pytest.approx((0.866, 0.5), abs=0.02)
    shot.object_guide = center, direction
    end_x, end_y = shot.path(1, 0)[1].end
    assert (end_y - y) / (end_x - x) == pytest.approx(direction[1] / direction[0])


def test_cue_line_and_white_stripes_are_not_an_object_guide():
    frame, shot = cut()
    assert object_guide(frame, shot) is None
    shot.balls.extend([(304, 228), (336, 252)])
    cv.line(frame, (288, 216), (352, 264), WHITE, 2)
    assert object_guide(frame, shot) is None


@pytest.mark.parametrize("start, end, width, color", [
    ((272, 204), (304, 228), 2, WHITE),  # too short outside the ball
    ((272, 204), (368, 276), 10, WHITE),  # too broad
    ((272, 204), (368, 276), 2, (160, 230, 245)),  # pale wood
    ((272, 204), (392, 204), 2, WHITE),  # incompatible with cut
    ((320, 240), (368, 276), 2, WHITE),  # detached
    ((272, 222), (368, 294), 2, WHITE),  # parallel but displaced
])
def test_rejects_unrelated_marks(start, end, width, color):
    frame, shot = cut()
    cv.line(frame, start, end, color, width)
    assert object_guide(frame, shot) is None


def test_rejects_stale_marker_or_different_first_ball():
    frame, shot = cut()
    cv.line(frame, (272, 204), (368, 276), WHITE, 2)
    shot.marker = (190, 180)
    assert object_guide(frame, shot) is None
    shot.marker = None
    shot.balls.append((148, 180))
    assert object_guide(frame, shot) is None


def test_rejects_competing_strokes():
    frame, shot = cut()
    cv.line(frame, (272, 204), (368, 276), WHITE, 2)
    cv.line(frame, (272, 204), (392, 204), WHITE, 2)
    assert object_guide(frame, shot) is None


def test_matching_guide_refines_only_the_first_transfer():
    balls = [(160, 150), (360, 178)]
    args = ((0, 0, 600, 300), 10, (50, 150), balls, (1, 0))
    normal = trace(*args)
    guided = trace(*args, object_guide=(balls[0], (100, 14)))
    assert guided[0] == normal[0]
    assert normal[1].kind == "rail"
    assert guided[1].target == 1
    assert guided[1].end[1] == pytest.approx(150 + (guided[1].end[0] - 160) * 0.14)
    assert trace(*args, object_guide=(balls[1], (1, 0.14))) == normal
    assert trace(*args, object_guide=(balls[0], (0, 0))) == normal
    assert trace(*args, object_guide=(balls[0], (0, 1))) == normal


def test_guide_is_ignored_after_cushion_or_prior_contact():
    bank = ((0, 0, 400, 200), 10, (40, 80), [(200, 100)], (1, -1))
    assert trace(*bank, object_guide=((200, 100), (1, 0.9))) == trace(*bank)
    chain = ((0, 0, 400, 200), 10, (40, 80), [(120, 80), (220, 80)], (1, 0))
    assert trace(*chain, object_guide=((220, 80), (1, 0.1))) == trace(*chain)
