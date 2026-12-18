"""Top-down, equal-radius billiard geometry in screen pixels (y increases down)."""

from dataclasses import dataclass
from math import dist, hypot, inf, isfinite, sqrt
from typing import Literal

Point = tuple[float, float]
Bounds = tuple[float, float, float, float]
GUIDE_ALIGNMENT = 0.98  # Allow about 11 degrees of center-detection error.


@dataclass(frozen=True)
class Segment:
    """Path of a ball's center up to a contact, cushion or pocket mouth."""

    start: Point
    end: Point
    stage: int  # 0 for the cue, then 1 for the first object ball, etc.
    kind: Literal["ball", "rail", "pocket"]
    target: int | None = None  # Original index in balls, only for a ball contact


def _rail(start: Point, unit: Point, box: Bounds) -> tuple[float, bool]:
    """Return distance to the next cushion and whether it runs vertically."""
    x, y = start
    dx, dy = unit
    left, top, right, bottom = box
    tx = ((right if dx > 0 else left) - x) / dx if dx else inf
    ty = ((bottom if dy > 0 else top) - y) / dy if dy else inf
    return min(tx, ty), tx < ty


def _pocket(hit: Point, vertical: bool, box: Bounds, radius: float) -> bool:
    """Approximate six pocket mouths along the center-accessible rectangle."""
    left, top, right, bottom = box
    if vertical:
        pos, low, high = hit[1], top, bottom
    else:
        pos, low, high = hit[0], left, right
    long_side = vertical == (bottom - top > right - left)
    # Allow some clearance for the ball on each side of the opening.
    clearance = 1.25 * radius
    return min(pos - low, high - pos) <= clearance or (
        long_side and abs(pos - (low + high) / 2) <= clearance
    )


def _first_contact(
    start: Point,
    unit: Point,
    remaining: dict[int, Point],
    diameter: float,
    limit: float,
    clear_to: float,
) -> tuple[float, int | None]:
    """Cast the center ray against object balls expanded by the moving radius."""
    dx, dy = unit
    nearest, target, best_offset = limit, None, inf
    for index, (x, y) in remaining.items():
        vx, vy = x - start[0], y - start[1]
        along = vx * dx + vy * dy
        if along <= 0:
            continue  # Already moving away, including from overlapping detections
        offset = abs(vx * dy - vy * dx)
        if offset >= diameter * (1 - 1e-12):
            continue  # Exact tangency transfers no momentum
        # A clear preview past the ball is stronger evidence than a grazing
        # overlap within the center detector's error (about 2 px at 1080p).
        if offset > 0.95 * diameter and along + diameter / 2 < clear_to:
            continue
        # In a tight rack, detected circles can already overlap by a few pixels.
        distance = max(0.0, along - sqrt(diameter**2 - offset**2))
        if distance < nearest or (distance == nearest and offset < best_offset):
            nearest, target, best_offset = distance, index, offset
    return nearest, target


def trace(
    bounds: Bounds,
    radius: float,
    cue: Point,
    balls: list[Point],
    direction: Point,
    max_contacts: int = 4,
    max_bounces: int = 1,
    *,
    rail_response: float = 1.0,
    preview: Point | None = None,
    object_guide: tuple[Point, Point] | None = None,
) -> list[Segment]:
    """Follow the transferred shot from the cue through successive object balls.

    Bounds are (left, top, right, bottom) at the inner cushion edges. Direction
    is a vector, not an endpoint. max_contacts counts transfers to follow, so
    zero draws the cue's path to its first hit. max_bounces counts reflections
    across the entire shot. The last segment still ends at the next event.

    Each struck ball starts at its own center and travels along the collision
    normal. Simultaneous hits favor the most central one, then input order.
    At each cushion, rail_response (0, 1] scales the reflected normal component
    relative to the tangential one. The default gives a mirror reflection.
    A visible cue preview can disambiguate a near tangent on the first ray.
    An object guide (center, outgoing vector) can refine the first direct hit
    only when both its target and direction agree with the collision.
    This is a guide, ignoring secondary motion, power, friction, spin and jaws.
    """
    left, top, right, bottom = bounds
    if not all(map(isfinite, (*bounds, radius))) or radius <= 0 or not 0 < rail_response <= 1:
        return []
    box = left + radius, top + radius, right - radius, bottom - radius
    x0, y0, x1, y1 = box
    if x0 >= x1 or y0 >= y1:
        return []

    def on_table(point: Point) -> bool:
        return left <= point[0] <= right and top <= point[1] <= bottom

    def clamp(point: Point) -> Point:
        # Small detection errors near a cushion must not cause a backward ray.
        return min(x1, max(x0, point[0])), min(y1, max(y0, point[1]))

    speed = hypot(*direction)
    if not on_table(cue) or not speed or not isfinite(speed):
        return []
    dx, dy = direction[0] / speed, direction[1] / speed
    remaining = {i: clamp(p) for i, p in enumerate(balls) if on_table(p)}
    start = clamp(cue)
    clear_to = 0.0
    if preview is not None:
        vx, vy = preview[0] - start[0], preview[1] - start[1]
        if abs(vx * dy - vy * dx) < 0.35 * radius:
            clear_to = vx * dx + vy * dy
    stage = bounces = 0
    path = []
    while True:
        limit, vertical = _rail(start, (dx, dy), box)
        distance, target = _first_contact(start, (dx, dy), remaining, 2 * radius, limit, clear_to)
        clear_to = 0.0
        end = clamp((start[0] + distance * dx, start[1] + distance * dy))
        if target is not None:
            path.append(Segment(start, end, stage, "ball", target))
            if stage >= max_contacts:
                break
            start = remaining.pop(target)
            vx, vy = start[0] - end[0], start[1] - end[1]
            length = hypot(vx, vy)
            if not length:
                break
            dx, dy = vx / length, vy / length
            if stage == 0 and bounces == 0 and object_guide is not None:
                center, (gx, gy) = object_guide
                speed = hypot(gx, gy)
                if (dist(center, balls[target]) <= 0.35 * radius
                        and speed > 0 and isfinite(speed)
                        and gx * dx + gy * dy >= GUIDE_ALIGNMENT * speed
                        and gx * direction[0] + gy * direction[1] > 0):
                    dx, dy = gx / speed, gy / speed
            stage += 1
        elif _pocket(end, vertical, box, radius):
            path.append(Segment(start, end, stage, "pocket"))
            break
        else:
            path.append(Segment(start, end, stage, "rail"))
            if bounces >= max_bounces:
                break
            if vertical:
                dx = -dx * rail_response
            else:
                dy = -dy * rail_response
            # The next collision calculation needs a unit ray.
            length = hypot(dx, dy)
            dx, dy = dx / length, dy / length
            start = end
            bounces += 1
    return path
