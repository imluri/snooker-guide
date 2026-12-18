"""Editable shot state shared by the editor and live guide."""

from dataclasses import dataclass
from math import dist

from .physics import Point, Segment, trace
from .vision import Detection


@dataclass
class Shot:
    size: tuple[int, int]
    radius: float
    cue: Point | None
    balls: list[Point]
    direction: Point | None = None
    warning: Point | None = None
    marker: Point | None = None
    object_guide: tuple[Point, Point] | None = None
    from_stick: bool = False

    @classmethod
    def from_detection(cls, size: tuple[int, int], result: Detection) -> "Shot":
        marker = None
        if len(result.whites) == 2 and result.cue in result.whites and result.direction:
            a, b = result.whites
            marker = b if result.cue == a else a
        return cls(size, result.radius, result.cue, list(result.balls),
                   result.direction or result.stick, result.warning, marker,
                   from_stick=result.direction is None and result.stick is not None)

    def aim(self, at: Point) -> None:
        self.from_stick = False
        self.warning = self.marker = self.object_guide = None
        if self.cue is not None and dist(self.cue, at) > 1:
            self.direction = at[0] - self.cue[0], at[1] - self.cue[1]

    def edit(self, at: Point, *, cue: bool) -> None:
        self.from_stick = False
        self.warning = self.marker = self.object_guide = None
        nearest = min(self.balls, key=lambda p: dist(at, p), default=None)
        if nearest is not None and dist(at, nearest) <= self.radius * 1.3:
            self.balls.remove(nearest)
            at = nearest
        elif not cue:
            if self.cue is None or dist(at, self.cue) > self.radius * 1.5:
                self.balls.append(at)
            return
        if cue:
            self.cue = at
            self.direction = None

    def path(self, contacts: int, bounces: int, rail_response: float = 1.0) -> list[Segment]:
        if self.cue is None or self.direction is None:
            return []
        return trace((0, 0, *self.size), self.radius, self.cue, self.balls,
                     self.direction, contacts, bounces, rail_response=rail_response,
                     preview=self.marker or self.warning, object_guide=self.object_guide)


def demo() -> Shot:
    """Three successive cuts, with the last ball aimed at the far corner."""
    cue = (165, 445)
    ghosts = [(420, 363), (676, 249), (898, 290)]
    radius = 21
    balls = []
    for a, b in zip(ghosts, [*ghosts[1:], (1179, 21)]):
        scale = 2 * radius / dist(a, b)
        balls.append((a[0] + scale * (b[0] - a[0]), a[1] + scale * (b[1] - a[1])))
    balls.extend([(157, 137), (350, 206), (625, 473), (838, 116), (1038, 419)])
    shot = Shot((1200, 600), radius, cue, balls)
    shot.aim(ghosts[0])
    return shot
