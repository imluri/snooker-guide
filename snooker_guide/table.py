"""Locate a horizontal, approximately 2:1 green or blue playing surface."""

import cv2
import numpy as np


def _inset(value: np.ndarray, depth: int) -> int:
    """Measure inward from one edge through the dark lip of a raised cushion."""
    # A median across the middle half ignores pockets, the cue and most balls.
    quarter = value.shape[1] // 4
    profile = np.median(value[:depth, quarter:-quarter], axis=1)
    cloth = np.median(profile[-(depth // 4):])
    dark = np.flatnonzero(profile < 0.8 * cloth)
    return int(dark[-1]) + 1 if dark.size else 0


def find_table(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) in BGR frame pixels, or None.

    Right and bottom are exclusive. The rectangle approximates the inside
    edges of the cushions, before accounting for ball radius. Expect a top-down
    view, a visible surround and a mostly unobstructed expanse of felt.
    """
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    if min(frame.shape[:2]) < 80:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    area = frame.shape[0] * frame.shape[1]
    best_area = 0.04 * area
    best = None

    # Separate green cloth from blue backgrounds and vice versa. Overlap
    # the hue ranges around teal to keep a mottled surface connected.
    for low, high in ((34, 93), (78, 126)):
        mask = cv2.inRange(hsv, (low, 60, 24), (high, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            size = cv2.contourArea(contour)
            if size <= best_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if h < 80 or not 1.65 <= w / h <= 2.35 or w * h > 0.97 * area:
                continue
            # Reject hollow outlines, scattered UI elements and irregular blobs.
            region = mask[y : y + h, x : x + w]
            if size < 0.75 * w * h or cv2.countNonZero(region) < 0.70 * w * h:
                continue
            value = hsv[y : y + h, x : x + w, 2]
            depth = round(h * 0.16)
            left = x + _inset(value.T, depth)
            right = x + w - _inset(value.T[::-1], depth)
            top = y + _inset(value, depth)
            bottom = y + h - _inset(value[::-1], depth)
            if 1.7 <= (right - left) / (bottom - top) <= 2.3:
                best_area = size
                best = left, top, right, bottom
    return best
