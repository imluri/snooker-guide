"""Track the cue and distinguish live aim from off-table cursor movement."""

from dataclasses import replace
from math import dist

import numpy as np

from .game_line import object_guide
from .model import Shot
from .physics import Point
from .vision import Detection, detect


class CueTracker:
    """A short history breaks ties. A manual correction lasts until the cue moves."""

    def __init__(self, anchor: Point | None = None, *, game_line: bool = False,
                 cue_stick: bool = False):
        self.game_line = game_line
        self.cue_stick = game_line and cue_stick
        self.anchor = anchor
        self.preferred = anchor
        self.previous = ()
        self.missed = 0

    def shot(self, frame: np.ndarray, radius: float | None) -> Shot:
        shot = Shot.from_detection(frame.shape[1::-1], self.read(frame, radius))
        if self.game_line and shot.direction is not None and not shot.from_stick:
            shot.object_guide = object_guide(frame, shot)
        return shot

    def read(self, frame: np.ndarray, radius: float | None) -> Detection:
        current = detect(frame, radius, preferred_cue=self.anchor or self.preferred,
                         game_line=self.game_line, cue_stick=self.cue_stick)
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
                        if self.game_line:
                            # Correct polarity without replacing the measured line angle.
                            dx, dy = current.direction
                            direction = -dx, -dy
                        else:
                            x, y = current.cue
                            length = dist(candidate, current.cue)
                            direction = (x - candidate[0]) / length, (y - candidate[1]) / length
                    # The shaft observation belonged to the other white disc.
                    current = replace(current, cue=candidate, direction=direction, stick=None)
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


def _same_layout(previous: Shot, current: Shot) -> bool:
    """Compare with a fixed reference so slow motion cannot accumulate as jitter."""
    r = previous.radius
    if (previous.size != current.size or previous.radius != current.radius
            or previous.cue is None or current.cue is None
            or dist(previous.cue, current.cue) > 0.24 * r
            or len(previous.balls) != len(current.balls)):
        return False
    # Detection order reflects edge strength, which varies between frames.
    return all(any(dist(p, q) <= 0.3 * r for q in current.balls) for p in previous.balls)


class LiveAim:
    """Choose a live direction without following the cursor onto the power bar."""

    HOLD_SECONDS = 8.0
    GAME_LINE_HOLD_SECONDS = 12.0
    MAX_FRAME_AGE = 0.75
    SETTLE_SECONDS = 0.2

    def __init__(self, *, game_line: bool = False):
        self.game_line = game_line
        self.reference: Shot | None = None
        self.locked: Shot | None = None
        self.marker_locked = False
        self.locked_at = self.settle_at = 0.0

    def resolve(self, shot: Shot, cursor: Point, *, pointer: bool,
                captured: float, now: float) -> tuple[Shot, str]:
        """Use rectified table coordinates and monotonic capture/paint timestamps.

        The same capture can be painted multiple times. Never extend a lock
        using a repaint, an inferred direction, or a manual cursor position.
        """
        pointer = pointer and not self.game_line
        if pointer or shot.cue is None or now - captured > self.MAX_FRAME_AGE:
            self.reference = self.locked = None
            self.settle_at = 0.0
            if shot.cue is None:
                # A lone white marker can outlast the cue for a few frames.
                self.settle_at = captured + self.SETTLE_SECONDS
                return self._blank(shot), "missing"
            if pointer:
                return self._manual(shot, cursor)
            return self._blank(shot), "waiting"

        hold = self.GAME_LINE_HOLD_SECONDS if self.game_line else self.HOLD_SECONDS
        if now - self.locked_at > hold:
            self.locked = None
        width, height = shot.size
        allow_pointer = not self.game_line and 0 <= cursor[0] < width and 0 <= cursor[1] < height
        marker_seen = shot.marker is not None or shot.warning is not None

        # A red contact preview can briefly be classified as a physical ball
        # when the projected line fades. Remove only that exact extra center
        # if the rest of the locked layout is unchanged.
        inferred_marker = False
        if (self.locked and self.locked.warning and shot.warning is None
                and (shot.direction is None or dist(shot.direction, self.locked.direction) < 0.12)
                and len(shot.balls) == len(self.locked.balls) + 1):
            balls = [p for p in shot.balls if dist(p, self.locked.warning) > 0.3 * shot.radius]
            candidate = replace(shot, balls=balls, warning=self.locked.warning)
            if _same_layout(self.locked, candidate):
                shot = candidate
                inferred_marker = True

        if self.reference is None:
            self.reference = shot
        elif not _same_layout(self.reference, shot):
            self.reference = shot
            self.locked = None
            # A moving cue or a leftover marker may look like a fresh aim
            # during the shot. Wait for the new layout to settle.
            self.settle_at = captured + self.SETTLE_SECONDS

        if captured < self.settle_at and not allow_pointer:
            return self._blank(shot), "waiting"
        # A retracting shaft can give a slightly different angle once the
        # contact marker vanishes. Keep the more precise marker-backed aim
        # off the table until a fresh marker appears or the lock expires.
        if self.game_line:
            # With the white stroke gone, the shaft can retract or shift a
            # few pixels. It must not overwrite or renew a measured line.
            prefer_lock = shot.from_stick and self.locked is not None and not self.locked.from_stick
        else:
            prefer_lock = self.locked is not None and self.marker_locked and not marker_seen
        if shot.direction is not None and (allow_pointer or not prefer_lock):
            if captured >= self.settle_at and not inferred_marker:
                self.locked, self.locked_at = shot, captured
                self.marker_locked = marker_seen
            if shot.from_stick:
                return shot, "stick"
            return shot, "game" if self.game_line else "auto"
        if allow_pointer:
            return self._manual(shot, cursor)
        if self.locked is not None:
            if self.game_line:
                # Hold the whole measured path. Small center shifts as the line
                # fades otherwise move a shallow bank or change a thin cut.
                return replace(self.locked), "held"
            return replace(shot, direction=self.locked.direction, warning=self.locked.warning,
                           marker=self.locked.marker), "held"
        return shot, "waiting"

    @staticmethod
    def _blank(shot: Shot) -> Shot:
        return replace(shot, direction=None, warning=None, marker=None, object_guide=None,
                       from_stick=False)

    @staticmethod
    def _manual(shot: Shot, cursor: Point) -> tuple[Shot, str]:
        result = replace(shot, direction=None)
        result.aim(cursor)
        return result, "pointer"
