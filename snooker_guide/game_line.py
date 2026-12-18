"""Read an optional second white stroke on the first object ball."""

from math import dist, hypot
from typing import TYPE_CHECKING

import cv2 as cv
import numpy as np

from .physics import GUIDE_ALIGNMENT, Point, trace
from .vision import _aim_line, _guide_mask

if TYPE_CHECKING:
    from .model import Shot


def object_guide(frame: np.ndarray, shot: "Shot") -> tuple[Point, Point] | None:
    """Refine a direct contact using only a stroke leaving its predicted target."""
    if (shot.cue is None or shot.direction is None or not shot.balls
            or frame.shape[:2] != shot.size[::-1]):
        return None
    r = shot.radius
    marker = shot.marker or shot.warning
    path = trace((0, 0, *shot.size), r, shot.cue, shot.balls, shot.direction,
                 max_contacts=0, max_bounces=0, preview=marker)
    if not path or path[0].target is None:
        return None
    hit = path[0].end
    if marker is not None and dist(hit, marker) > 0.55 * r:
        return None
    target = shot.balls[path[0].target]
    x, y = target
    # Remove bright stripes and the cue preview before looking for a separate
    # stroke. The game's outgoing line spans roughly five radii beyond the ball.
    left, top = max(0, round(x - 7 * r)), max(0, round(y - 7 * r))
    crop = frame[top:round(y + 7 * r), left:round(x + 7 * r)]
    mask = _guide_mask(crop, r)
    for bx, by in [*shot.balls, shot.cue, marker or hit]:
        cv.circle(mask, (round(bx - left), round(by - top)), round(1.15 * r), 0, -1)
    guide = _aim_line(mask, (x - left, y - top), r, strict=True)
    if guide is None:
        return None
    dx, dy = guide
    nx, ny = x - hit[0], y - hit[1]
    if (nx * dx + ny * dy < GUIDE_ALIGNMENT * hypot(nx, ny)
            or dx * shot.direction[0] + dy * shot.direction[1] <= 0):
        return None
    return target, guide
