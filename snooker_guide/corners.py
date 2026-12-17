"""Refine coarse table bounds into four inside cushion intersections."""

import cv2 as cv
import numpy as np

Point = tuple[float, float]
Corners = tuple[Point, Point, Point, Point]
Line = tuple[float, float]


def _rail(
    frame: np.ndarray,
    felt: np.ndarray,
    edge: int,
    inward: int,
    start: int,
    stop: int,
    depth: int,
) -> Line | None:
    """Fit x = slope * y + intercept, transposing the frame for horizontal rails."""
    # Sample both halves of the cushion, skipping corner and center pockets.
    span = stop - start
    rows = np.arange(start + span // 10, stop - span // 10, max(1, span // 160))
    rows = rows[np.abs(rows - (start + stop) / 2) > span * 0.06]
    lo, hi = max(0, edge - depth), min(frame.shape[1], edge + depth)
    if hi - lo < 5:
        return None

    # The inside lip of a raised cushion is the sharp transition back to
    # felt color. Its opposite edge often has a similarly strong contrast.
    pixels = frame[rows, lo:hi].astype(np.float32)
    difference = np.max(np.abs(pixels - felt), axis=2)
    contrast = -inward * np.diff(cv.GaussianBlur(difference, (3, 3), 0.65), axis=1)
    peak = contrast.argmax(axis=1)
    strong = contrast.max(axis=1) >= 8
    if strong.mean() < 0.55:
        return None

    # Reject cue sticks, balls and UI covering part of a cushion. Require
    # support over most of the side before extrapolating toward the pockets.
    points = np.column_stack((rows, lo + peak + 1)).astype(np.float32)
    vx, vy, u, v = cv.fitLine(points[strong], cv.DIST_WELSCH, 0, 0.01, 0.001).ravel()
    if abs(vx) < 0.99:
        return None
    error = points[:, 1] - (v + (rows - u) * (vy / vx))
    good = strong & (np.abs(error) < max(1.5, depth * 0.06))
    if good.mean() < 0.55 or np.ptp(rows[good]) < span * 0.55:
        return None

    slope, intercept = np.polyfit(rows[good], points[good, 1], 1)
    if max(abs(slope * y + intercept - edge) for y in (start, stop)) > depth:
        return None
    if abs(slope) * span < max(1.5, depth * 0.08):
        return 0.0, float(edge)
    return float(slope), float(intercept)


def _intersection(side: Line, end: Line) -> Point:
    # x = a*y + b and y = c*x + d
    (a, b), (c, d) = side, end
    x = (a * d + b) / (1 - a * c)
    return x, c * x + d


def find_corners(frame: np.ndarray, bounds: tuple[int, int, int, int]) -> Corners:
    """Return TL, TR, BR, BL in full-frame BGR pixel coordinates.

    Bounds use the same exclusive right and bottom edges as find_table.
    Keep the supplied rectangle for flat, uncertain or cropped tables.
    """
    x0, y0, x1, y1 = bounds
    rect = ((float(x0), float(y0)), (float(x1), float(y0)),
            (float(x1), float(y1)), (float(x0), float(y1)))
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return rect
    h, w = frame.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h) or min(x1 - x0, y1 - y0) < 80:
        return rect

    step = max(1, (y1 - y0) // 60)
    felt = np.median(frame[y0:y1:step, x0:x1:step], axis=(0, 1)).astype(np.float32)
    depth = max(5, round((y1 - y0) * 0.05))
    transposed = frame.swapaxes(0, 1)
    left = _rail(frame, felt, x0, 1, y0, y1, depth)
    right = _rail(frame, felt, x1, -1, y0, y1, depth)
    top = _rail(transposed, felt, y0, 1, x0, x1, depth)
    bottom = _rail(transposed, felt, y1, -1, x0, x1, depth)
    if left is None or right is None or top is None or bottom is None:
        return rect
    corners = (_intersection(left, top), _intersection(right, top),
               _intersection(right, bottom), _intersection(left, bottom))
    if any(not (0 <= x <= w and 0 <= y <= h) for x, y in corners):
        return rect
    return corners


def tilted_pool(quad: Corners) -> bool:
    """Match the nearly level, centered perspective of the tested pool camera."""
    tl, tr, br, bl = quad
    top, bottom = tr[0] - tl[0], br[0] - bl[0]
    height = bl[1] - tl[1]
    return (height > 0 and top > 0 and 1.96 <= (top + bottom) / (2 * height) <= 2.08
            and 1.02 <= bottom / top <= 1.04
            and max(abs(tl[1] - tr[1]), abs(bl[1] - br[1])) < height * 0.005
            and abs((tl[0] - bl[0]) - (br[0] - tr[0])) < height * 0.012)


def auto_corners(frame: np.ndarray, bounds: tuple[int, int, int, int]) -> Corners:
    """Suggest the playing plane, including the visible part of balls at a rail."""
    lip = find_corners(frame, bounds)
    if not tilted_pool(lip):
        return lip
    # On this raised table the center at contact projects just inside the lip,
    # about 0.1 radii at the ends and 0.55 radii at the sides. Extend the
    # selection so the physics boundary is one radius beyond those centers.
    # Show it in the picker before capture. Never expand a manual selection.
    unit = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])
    project = cv.getPerspectiveTransform(unit, np.float32(lip))
    expanded = unit + (2 * unit - 1) * 0.0155
    points = cv.perspectiveTransform(expanded[None], project)[0]
    h, w = frame.shape[:2]
    if any(not (0 <= x <= w and 0 <= y <= h) for x, y in points):
        return lip
    return tuple((float(x), float(y)) for x, y in points)
