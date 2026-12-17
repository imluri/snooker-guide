"""Synthetic shot layouts in screen coordinates."""

import pytest

from snooker_guide.physics import Segment, trace

TABLE = (0, 0, 400, 200)


def test_nearest_hit_wins_and_index_is_preserved():
    balls = [(80, 100), (-5, 100), (190, 100), (350, 100)]
    path = trace(TABLE, 10, (300, 100), balls, (-30, 0), max_bounces=0)
    assert path == [
        Segment((300, 100), (210, 100), 0, "ball", 2),
        Segment((190, 100), (100, 100), 1, "ball", 0),
        Segment((80, 100), (10, 100), 2, "rail"),
    ]


def test_cut_transfers_along_normal_then_hits_next_ball():
    # At (100, 80) the cue touches the target along a 3-4-5 triangle.
    balls = [(116, 92), (196, 152)]
    path = trace(TABLE, 10, (40, 80), balls, (1, 0), max_contacts=1)
    assert path[0] == Segment((40, 80), (100, 80), 0, "ball", 0)
    assert path[1].start == balls[0]
    assert path[1].end == pytest.approx((180, 140))
    assert path[1].target == 1
    assert len(path) == 2


def test_exact_graze_is_ignored_but_shallow_cut_is_detected():
    balls = [(100, 120), (200, 119.9)]
    path = trace(TABLE, 10, (40, 100), balls, (1, 0), max_contacts=0)
    assert len(path) == 1
    assert path[0].target == 1
    assert 198 < path[0].end[0] < 199


def test_tight_rack_allows_immediate_transfers_without_repeating_balls():
    balls = [(80, 100), (99, 100), (119, 100), (137, 100)]
    path = trace(TABLE, 10, (40, 100), balls, (1, 0))
    assert [seg.target for seg in path] == [0, 1, 2, 3, None, None]
    assert all(seg.start == seg.end for seg in path[1:4])
    assert [seg.stage for seg in path] == [0, 1, 2, 3, 4, 4]


def test_overlap_behind_cue_is_skipped_and_direct_contact_preferred():
    balls = [(35, 100), (56, 110), (59, 100)]
    path = trace(TABLE, 10, (40, 100), balls, (1, 0), max_contacts=0)
    assert path == [Segment((40, 100), (40, 100), 0, "ball", 2)]


def test_bank_reaches_object_and_uses_shared_reflection_budget():
    path = trace(TABLE, 10, (40, 80), [(200, 100)], (1, -1), max_bounces=1)
    assert [seg.kind for seg in path] == ["rail", "ball", "rail"]
    assert [seg.stage for seg in path] == [0, 0, 1]
    assert path[0].end == pytest.approx((110, 10))
    assert path[1].start == path[0].end
    assert path[2].end == pytest.approx((290, 190))


@pytest.mark.parametrize(
    ("direction", "end"),
    [
        ((-19, -9), (10, 10)),
        ((19, -9), (390, 10)),
        ((-19, 9), (10, 190)),
        ((19, 9), (390, 190)),
        ((0, 1), (200, 190)),
        ((0, -1), (200, 10)),
    ],
)
def test_pockets_terminate_at_inset_boundary(direction, end):
    path = trace(TABLE, 10, (200, 100), [], direction)
    assert len(path) == 1
    assert path[0].kind == "pocket"
    assert path[0].end == pytest.approx(end)


def test_portrait_table_has_middle_pockets_on_vertical_sides():
    path = trace((10, 20, 210, 420), 10, (100, 220), [], (-1, 0))
    assert path == [Segment((100, 220), (20, 220), 0, "pocket")]


def test_near_rail_detection_is_clamped_before_bouncing():
    path = trace(TABLE, 10, (4, 100), [], (-1, 0))
    assert path == [
        Segment((10, 100), (10, 100), 0, "rail"),
        Segment((10, 100), (390, 100), 0, "rail"),
    ]


def test_invalid_geometry_yields_no_guide():
    assert trace(TABLE, 10, (40, 80), [], (0, 0)) == []
    assert trace(TABLE, 10, (40, 80), [], (float("nan"), 0)) == []
    assert trace(TABLE, 100, (40, 80), [], (1, 0)) == []
    assert trace(TABLE, 10, (450, 80), [], (1, 0)) == []
