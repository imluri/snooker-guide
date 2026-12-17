"""Rectify the cushion plane for detection, then project guides back onto it."""

from math import ceil, dist, floor

import cv2
import numpy as np
from PySide6.QtGui import QTransform

from .physics import Point

Box = tuple[int, int, int, int]
Quad = tuple[Point, Point, Point, Point]


def rectangle(box: Box) -> Quad:
    left, top, right, bottom = box
    return (left, top), (right, top), (right, bottom), (left, bottom)


def valid(quad: Quad) -> bool:
    """Corners must go clockwise from upper left without crossing or collapsing."""
    tl, tr, br, bl = quad
    return (min(tr[0], br[0]) - max(tl[0], bl[0]) >= 160
            and min(bl[1], br[1]) - max(tl[1], tr[1]) >= 80
            and cv2.isContourConvex(np.float32(quad)))


class TableView:
    """All matrix coordinates are relative to the tight physical screen crop."""

    def __init__(self, quad: Quad):
        if not valid(quad):
            raise ValueError("Place the four handles at the inner cushion corners.")
        self.quad = quad
        xs, ys = zip(*quad)
        left, top = floor(min(xs)), floor(min(ys))
        self.bounds = left, top, ceil(max(xs)), ceil(max(ys))
        tl, tr, br, bl = quad
        width = round((dist(tl, tr) + dist(bl, br)) / 2)
        height = round((dist(tl, bl) + dist(tr, br)) / 2)
        # Undo foreshortening of a standard table. Preserve nonstandard crops.
        if 1.65 <= width / height <= 2.35:
            height = round(width / 2)
        self.size = width, height
        src = np.float32(quad) - np.float32([left, top])
        dst = np.float32(rectangle((0, 0, width, height)))
        self.identity = np.array_equal(src, dst)
        self.to_table = cv2.getPerspectiveTransform(src, dst)
        # QTransform multiplies row vectors. OpenCV matrices use column vectors.
        self.to_screen = QTransform(*cv2.getPerspectiveTransform(dst, src).T.ravel())
        self.to_pointer = QTransform(*self.to_table.T.ravel())

    def rectify(self, crop: np.ndarray) -> np.ndarray:
        if self.identity:
            return np.ascontiguousarray(crop)
        return cv2.warpPerspective(crop, self.to_table, self.size,
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def extract(self, frame: np.ndarray) -> np.ndarray:
        x, y, right, bottom = self.bounds
        # Returning a slice can accidentally retain the entire desktop image.
        crop = frame[y:bottom, x:right]
        return crop.copy() if self.identity else self.rectify(crop)
