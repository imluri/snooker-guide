"""Distinguish a cue covered by a placement badge from a black object ball."""

from math import dist

import cv2 as cv
import numpy as np
import pytest

from snooker_guide.vision import detect


def scene(*, stick=True, line=True, rim=True, glyph=True, eight=False):
    frame = np.full((646, 1292, 3), (42, 85, 42), np.uint8)
    marker, cue, target = (934, 222), (950, 384), (930, 177)
    cv.circle(frame, target, 22, (61, 116, 215), -1, cv.LINE_AA)
    if stick:
        cv.line(frame, (953, 412), (975, 640), (151, 163, 202), 7, cv.LINE_AA)
    if line:
        cv.line(frame, cue, marker, (250, 250, 250), 4, cv.LINE_AA)
    cv.ellipse(frame, marker, (23, 22), 0, 0, 360, (220, 228, 220), -1, cv.LINE_AA)
    if eight:
        cv.circle(frame, cue, 23, (13, 11, 13), -1, cv.LINE_AA)
        cv.circle(frame, cue, 10, (241, 237, 244), -1, cv.LINE_AA)
        cv.putText(frame, "8", (945, 390), cv.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15))
        return frame

    if rim:
        cv.ellipse(frame, cue, (24, 22), 0, 0, 360, (237, 225, 233), -1, cv.LINE_AA)
    for pad, color in [(1, (171, 172, 171)), (0, (42, 40, 38))]:
        for y in (368, 400):
            for x in (934, 966):
                cv.circle(frame, (x, y), 5 + pad, color, -1, cv.LINE_AA)
        cv.rectangle(frame, (929 - pad, 368), (971 + pad, 400), color, -1)
        cv.rectangle(frame, (934, 363 - pad), (966, 405 + pad), color, -1)
    if glyph:
        for x, y in [(942, 382), (946, 376), (950, 374), (954, 377), (958, 380)]:
            cv.line(frame, (x, 387), (x, y), (250, 250, 250), 2, cv.LINE_AA)
        cv.rectangle(frame, (945, 384), (957, 395), (250, 250, 250), -1, cv.LINE_AA)
    return frame


@pytest.mark.parametrize("scale", [0.5, 0.75, 1, 1.5])
def test_placement_aims_from_covered_cue_toward_marker(scale):
    frame = cv.resize(scene(), None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    result = detect(frame, preferred_cue=(934 * scale, 222 * scale))
    assert result.cue == pytest.approx((950 * scale, 384 * scale), abs=1.5)
    assert result.direction == pytest.approx((-0.098, -0.995), abs=0.01)
    assert len(result.whites) == 2
    assert len(result.balls) == 1
    assert result.balls[0] == pytest.approx((930 * scale, 177 * scale), abs=1.5)


@pytest.mark.parametrize("missing", ["stick", "line", "rim", "glyph", "eight"])
def test_require_all_placement_evidence_and_preserve_eight_ball(missing):
    result = detect(scene(**{missing: missing == "eight"}))
    assert result.cue == pytest.approx((934, 222), abs=1)
    assert len(result.whites) == 1
    assert any(dist(p, (950, 384)) < 2 for p in result.balls)
