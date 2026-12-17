"""Find balls and an optional white aim line on a tightly cropped, top-down table.

The most common color should be felt. All balls should share one apparent radius.
Positions and radii are in input pixels, with the origin at the crop's upper left.
"""

from dataclasses import dataclass
from math import dist, isfinite, pi

import cv2 as cv
import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class Detection:
    cue: Point | None
    balls: list[Point]
    radius: float
    direction: Point | None


def _centers(frame: np.ndarray, radius: float) -> list[Point]:
    # Bound the cost on large displays while keeping the circle template detailed.
    scale = min(14 / radius, 2, 1400 / max(frame.shape[:2]))
    r = radius * scale
    if r < 3:
        return []
    small = cv.resize(frame, None, fx=scale, fy=scale,
                      interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)

    # No fixed felt hue. Skip heavily textured frames when another window
    # obscures the table instead of interpreting its content as a rack.
    felt = np.median(small[::12, ::12], axis=(0, 1))
    cloth = cv.inRange(small, felt - 30, felt + 30)
    if cv.countNonZero(cloth) < 0.25 * cloth.size:
        return []

    # Count circumferential edges, allowing for shading and slightly elliptical
    # shapes. A color edge can separate two touching balls of similar luminance.
    size = round(1.35 * r)
    y, x = np.ogrid[-size:size + 1, -size:size + 1]
    delta = (np.hypot(x, y) - r) / (0.10 * r + 0.15)
    ring = np.exp(-0.5 * delta**2) / (2 * pi * r * 255)
    edges = cv.Canny(cv.GaussianBlur(small, (5, 5), 0.8), 35, 75)
    scores = cv.filter2D(edges, cv.CV_32F, ring.astype(np.float32),
                         borderType=cv.BORDER_CONSTANT)

    # Reject thin cue sticks, drawn lines, and centers in the cushion or pocket.
    scores[cv.blur(cloth, (round(r), round(r))) > 64] = 0
    margin = max(2, round(0.76 * r))
    scores[:margin] = scores[-margin:] = 0
    scores[:, :margin] = scores[:, -margin:] = 0
    peaks = cv.dilate(scores, np.ones((2 * margin + 1,) * 2, np.uint8))
    ys, xs = np.where((scores >= 0.53) & (scores == peaks))

    found: list[Point] = []
    # Limit work even if a different, highly textured window covers the table.
    for i in np.argsort(scores[ys, xs])[::-1][:80]:
        x, y = int(xs[i]), int(ys[i])
        # Half of a pocket rim can match part of the template at a rail.
        rail_distance = min(x, y, scores.shape[1] - x, scores.shape[0] - y)
        if rail_distance < 1.3 * r and scores[y, x] < 0.72:
            continue
        if any(dist(point, (x, y)) < 1.62 * r for point in found):
            continue
        moments = cv.moments(scores[y - 2:y + 3, x - 2:x + 3] ** 4)
        found.append((x - 2 + moments["m10"] / moments["m00"],
                      y - 2 + moments["m01"] / moments["m00"]))

    # Pixel centers shift by half a pixel when resizing.
    return [((x + 0.5) / scale - 0.5, (y + 0.5) / scale - 0.5) for x, y in found]


def _aim_line(white: np.ndarray, cue: Point, r: float) -> Point | None:
    """Fit a thin white segment starting just outside the cue ball."""
    best_length = 1.4 * r
    direction = None
    contours, _ = cv.findContours(white, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _, _, w, h = cv.boundingRect(contour)
        if w + h < best_length:
            continue
        (x, y), sides, _ = cv.minAreaRect(contour)
        width, length = sorted(sides)
        if length <= best_length or width > max(4, 0.42 * r):
            continue
        vx, vy, _, _ = cv.fitLine(contour, cv.DIST_L2, 0, 0.01, 0.01).ravel().tolist()
        dx, dy = x - cue[0], y - cue[1]
        along = vx * dx + vy * dy
        gap = abs(along) - length / 2
        if not 0.75 * r < gap < 2.6 * r or abs(vx * dy - vy * dx) > 0.45 * r:
            continue
        direction = (vx, vy) if along > 0 else (-vx, -vy)
        best_length = length
    return direction


def detect(frame: np.ndarray, radius: float | None = None) -> Detection:
    """Read a BGR uint8 crop. The default radius suits a pool table 28.5 radii tall.

    A missing cue or line is reported as None. White location markers can look
    like extra cue balls, so prefer the bright ball away from contact points.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a BGR uint8 frame")
    h, w = frame.shape[:2]
    r = h / 28.5 if radius is None else float(radius)
    if not isfinite(r) or r <= 0:
        raise ValueError("Ball radius must be positive and finite")
    if min(w, h) < 2 * r or r < 2:
        return Detection(None, [], r, None)

    centers = _centers(frame, r)
    balls: list[Point] = []
    whites: list[tuple[Point, float]] = []
    # Sample most of the disc. A stripe or number patch may be white at the
    # center, but usually has color around its perimeter.
    y, x = np.mgrid[-5:6, -5:6]
    samples = np.stack((x, y), axis=-1)[x**2 + y**2 <= 25] * (0.90 * r / 5)
    for center in centers:
        xx, yy = np.rint(samples + center).astype(int).T
        pixels = frame[yy.clip(0, h - 1), xx.clip(0, w - 1)]
        neutral = (pixels.min(axis=1) >= 160) & (np.ptp(pixels, axis=1) <= 45)
        if neutral.mean() > 0.86:
            whites.append((center, float(pixels.mean())))
        else:
            balls.append(center)

    if not whites:
        return Detection(None, balls, r, None)

    def cue_score(candidate: tuple[Point, float]) -> float:
        point, brightness = candidate
        x, y = point
        on_rail = min(x, y, w - x, h - y) < 1.3 * r
        touching = any(dist(point, p) < 2.25 * r for p in balls)
        return brightness - 30 * (touching or on_rail)

    cue, _ = max(whites, key=cue_score)
    white = cv.inRange(frame, (185, 185, 185), (255, 255, 255))
    for x, y in centers:
        cv.circle(white, (round(x), round(y)), round(1.15 * r), 0, -1)
    return Detection(cue, balls, r, _aim_line(white, cue, r))


def estimate_radius(frame: np.ndarray) -> float:
    """Try common table proportions once during calibration, largest balls first."""
    h, w = frame.shape[:2]
    default = h / 28.5
    felt = np.median(frame[::12, ::12], axis=(0, 1))
    angles = np.arange(24) * pi / 12
    ring = np.column_stack((np.cos(angles), np.sin(angles)))

    for radius in (default, h / 44.5, h / 68):
        result = detect(frame, radius)
        if result.cue is None or not 1 <= len(result.balls) <= 21:
            continue

        # A white number patch can look like a smaller cue. Prefer a complete
        # ball with at least half its surrounding ring on the cloth.
        x, y = np.rint(result.cue + 1.3 * radius * ring).astype(int).T
        pixels = frame[y.clip(0, h - 1), x.clip(0, w - 1)]
        if np.mean(np.max(np.abs(pixels - felt), axis=1) <= 35) >= 0.5:
            return radius
    return default
