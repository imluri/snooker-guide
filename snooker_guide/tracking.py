"""Use stationary white-ball positions as evidence while the player aims."""

from dataclasses import replace
from math import dist

import numpy as np

from .physics import Point
from .vision import Detection, detect


class CueTracker:
    """A short history breaks ties. A manual correction lasts until the cue moves."""

    def __init__(self, anchor: Point | None = None):
        self.anchor = anchor
        self.preferred = anchor
        self.previous = ()
        self.missed = 0

    def read(self, frame: np.ndarray, radius: float | None) -> Detection:
        current = detect(frame, radius, preferred_cue=self.anchor or self.preferred)
        r = current.radius
        whites = current.whites
        if self.anchor is not None:
            # Do not lock onto empty felt or the old location after a shot.
            candidate = min(whites, key=lambda p: dist(p, self.anchor), default=None)
            if candidate is not None and dist(candidate, self.anchor) <= 0.65 * r:
                self.missed = 0
                if candidate != current.cue:
                    direction = None
                    if len(whites) == 2 and current.direction is not None:
                        x, y = current.cue
                        length = dist(candidate, current.cue)
                        direction = (x - candidate[0]) / length, (y - candidate[1]) / length
                    current = replace(current, cue=candidate, direction=direction)
            else:
                self.missed += 1
                if self.missed >= 3:
                    self.anchor = None
        # If the destination moves as the stick turns, the real cue stays put.
        stationary = [p for p in whites if any(dist(p, old) < 0.18 * r for old in self.previous)]
        if len(whites) == len(self.previous) == 2 and len(stationary) == 1:
            self.preferred = stationary[0]
        else:
            self.preferred = current.cue
        self.previous = whites
        return current
