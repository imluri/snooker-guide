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
    whites: tuple[Point, ...] = ()
    warning: Point | None = None
    stick: Point | None = None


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
    # A 3D ball can extend past the inside cushion line in screen space.
    # Keep its visible arc and apply the stricter rail score below.
    margin = max(2, round(0.48 * r))
    scores[:margin] = scores[-margin:] = 0
    scores[:, :margin] = scores[:, -margin:] = 0
    # Keep distinct nearby peaks until we know whether they are overlapping
    # white discs or duplicate detections of a physical ball.
    peaks = cv.dilate(scores, np.ones((2 * round(0.45 * r) + 1,) * 2, np.uint8))
    ys, xs = np.where((scores >= 0.53) & (scores == peaks))

    found: list[Point] = []
    # Limit work even if a different, highly textured window covers the table.
    for i in np.argsort(scores[ys, xs])[::-1][:80]:
        x, y = int(xs[i]), int(ys[i])
        # Half of a pocket rim can match part of the template at a rail.
        rail_distance = min(x, y, scores.shape[1] - x, scores.shape[0] - y)
        if rail_distance < 1.3 * r and scores[y, x] < 0.72:
            continue
        moments = cv.moments(scores[y - 2:y + 3, x - 2:x + 3] ** 4)
        found.append((x - 2 + moments["m10"] / moments["m00"],
                      y - 2 + moments["m01"] / moments["m00"]))

    # Pixel centers shift by half a pixel when resizing.
    return [((x + 0.5) / scale - 0.5, (y + 0.5) / scale - 0.5) for x, y in found]


def _guide_mask(frame: np.ndarray, r: float) -> np.ndarray:
    """Keep the neutral stroke and reject pale wood and colored highlights."""
    b, g, red = cv.split(frame)
    low = cv.min(b, cv.min(g, red))
    high = cv.max(b, cv.max(g, red))
    # A thin stroke blends with the cloth as the table gets smaller.
    threshold = 155 if r < 10 else 210 if r < 14 else 225
    mask = cv.inRange(low, threshold, 255)
    mask[high - low > 12] = 0
    return mask


def _aim_line(white: np.ndarray, cue: Point, r: float, marker: Point | None = None,
              *, strict: bool = False) -> Point | None:
    """Fit a thin white segment starting just outside the cue ball."""
    best_length = 0.45 * r if strict and marker is not None else 1.4 * r
    direction = None
    # On a short visible stroke the intermediate edge pixels matter for angle.
    contour_mode = cv.CHAIN_APPROX_NONE if strict else cv.CHAIN_APPROX_SIMPLE
    contours, _ = cv.findContours(white, cv.RETR_EXTERNAL, contour_mode)
    for contour in contours:
        _, _, w, h = cv.boundingRect(contour)
        if w + h < best_length:
            continue
        (x, y), sides, _ = cv.minAreaRect(contour)
        width, length = sorted(sides)
        if length <= best_length or width > max(4, 0.42 * r):
            continue
        if strict and (width > max(3, 0.30 * r) or length < max(5, 2.5 * width)):
            continue
        vx, vy, _, _ = cv.fitLine(contour, cv.DIST_L2, 0, 0.01, 0.01).ravel().tolist()
        dx, dy = x - cue[0], y - cue[1]
        along = vx * dx + vy * dy
        gap = abs(along) - length / 2
        offset = vx * dy - vy * dx
        if not 0.75 * r < gap < 2.6 * r:
            continue
        if strict and gap > (1.65 if marker is not None else 1.4) * r + 1:
            continue
        if marker is not None:
            # At a tilted rail both white centers can be displaced equally
            # from the guide. Require a line spanning them with matching offsets.
            mx, my = x - marker[0], y - marker[1]
            far = vx * mx + vy * my
            far_gap = abs(far) - length / 2
            far_offset = vx * my - vy * mx
            if strict and far_gap > 1.65 * r + 1:
                continue
            if (along * far >= 0 or not 0.75 * r < far_gap < 2 * r or gap > 2 * r
                    or max(abs(offset), abs(far_offset)) > 0.8 * r
                    or abs(offset - far_offset) > 0.35 * r):
                continue
        elif abs(offset) > 0.45 * r:
            continue
        if strict and direction is not None:
            return None  # More than one plausible stroke at the cue.
        direction = (vx, vy) if along > 0 else (-vx, -vy)
        if not strict:
            best_length = length
    return direction


def _shaft_length(frame: np.ndarray, cue: Point, aim: Point, r: float) -> float:
    """Measure a continuous narrow shaft behind the cue in units of ball radii.

    Compare the center of the expected stick with both its sides. This works
    with pale wood and dark shafts, without treating a nearby ball as a stick.
    """
    h, w = frame.shape[:2]
    along = np.arange(1.2, 9, 0.2, dtype=np.float32) * r
    across = np.array([-.60, -.1, 0, .1, .60], np.float32)[:, None] * r
    dx, dy = aim
    x = cue[0] - along * dx - across * dy
    y = cue[1] - along * dy + across * dx
    valid = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(axis=0)
    samples = cv.remap(frame, x, y, cv.INTER_LINEAR).astype(np.int16)
    left, right = samples[0], samples[-1]
    center = samples[1:-1]
    contrast = np.minimum(np.abs(center - left).max(axis=2),
                          np.abs(center - right).max(axis=2))
    narrow = (np.abs(left - right).max(axis=1) < 40) & valid
    shaft = narrow & ((contrast > 23) & (center.min(axis=2) < 225)).any(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, shaft, False]))
    return max((0.2 * (b - a) for a, b in edges.reshape(-1, 2) if a <= 12), default=0.0)


def _shaft_aim(frame: np.ndarray, cue: Point, r: float, *, attached: bool = False) -> Point | None:
    """Measure the direction away from a visible shaft behind the cue ball."""
    angles = np.deg2rad(np.arange(360, dtype=np.float32))[:, None]
    dx, dy = np.cos(angles), np.sin(angles)
    depth = np.arange(1.25, 14, 0.25, dtype=np.float32) * r
    x, y = cue[0] + depth * dx, cue[1] + depth * dy

    # Follow narrow features with similar cloth on both sides. A crossing
    # ball can interrupt the shaft, so count support along the entire ray.
    def sample(offset):
        pixels = cv.remap(frame, x - offset * dy, y + offset * dx, cv.INTER_LINEAR)
        return pixels.astype(np.int16)

    center = sample(0)
    left, right = sample(-0.55 * r), sample(0.55 * r)
    sides = (np.abs(left - right).max(axis=2) < 35) & (left.max(axis=2) > 25)
    contrast = np.abs(center - (left + right) // 2).max(axis=2)
    b, g, red = cv.split(center)
    # Require wood-tone pixels along the shaft. This prevents a white
    # outgoing guide on the other side of the target from reversing the aim.
    wood = (red > b + 10) & (red > g + 5) & (red > 100) & (red - b < 130)
    hits = sides & (contrast > 35) & wood
    support = hits.sum(axis=1)
    support[hits[:, :9].sum(axis=1) < 3] = 0
    if attached:
        # A withdrawn stick can swivel while power is being set. Require a
        # narrow tip by 1.75 radii, allowing a short pale ferrule before wood.
        tip = (sides[:, :6] & (contrast[:, :6] > 35) & (red[:, :6] > 100)
               & (red[:, :6] > g[:, :6] + 5))
        support[~tip[:, :3].any(axis=1) | (tip.sum(axis=1) < 4)] = 0
    peak = support.argmax()
    if support[peak] < 16:
        return None
    nearby = np.abs((np.arange(360) - peak + 180) % 360 - 180) < 5
    if support[~nearby].max() >= 0.8 * support[peak]:
        return None
    # Average adjacent rays across the shaft, then point away from the stick.
    weight = (support * nearby).astype(float) ** 3
    vector = weight @ np.hstack((dx, dy))
    vx, vy = -vector / np.linalg.norm(vector)
    return float(vx), float(vy)


def _white_score(pixels: np.ndarray, inner: np.ndarray) -> float:
    # A translucent destination disc tends to pick up the felt color. The
    # physical ball often has a pink cast and a shaded rim. Brightness alone
    # is unreliable, especially with the cue ball against a cushion.
    blue, green, red = np.median(pixels, axis=0)
    tint = (blue + red) / 2 - green
    shading = np.median(pixels[inner]) - np.median(pixels[~inner])
    return float(np.clip(tint / 6, -1, 1) + np.clip(shading / 10, 0, 1)
                 + (pixels.mean() - 210) / 180)


def _placement_icon(frame: np.ndarray, center: Point, r: float) -> bool:
    """Recognize a dark placement badge covering the middle of the white ball."""
    x, y = center
    top, left = max(0, round(y - 1.3 * r)), max(0, round(x - 1.3 * r))
    patch = frame[top:round(y + 1.3 * r), left:round(x + 1.3 * r)]
    dark = cv.inRange(patch, (0, 0, 0), (90, 90, 90))
    dark[np.ptp(patch, axis=2) > 25] = 0
    contours, _ = cv.findContours(dark, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    contour = max(contours, key=cv.contourArea)
    x, y, w, h = cv.boundingRect(contour)
    if (min(w, h) < 1.45 * r or max(w, h) > 2.2 * r or not 0.8 < w / h < 1.25
            or cv.contourArea(contour) < 0.84 * (w - 1) * (h - 1)):
        return False

    # Look for a central white glyph and the two exposed pale slivers of
    # cue ball. A round black eight ball with a number patch lacks both rims.
    bright = patch.min(axis=2) > 145
    glyph = bright[y + h // 5:y + 4 * h // 5, x + w // 5:x + 4 * w // 5]
    cy, cx = np.where(glyph)
    if not 0.03 < glyph.mean() < 0.65 or min(np.ptp(cx), np.ptp(cy)) < 0.4 * r:
        return False
    b, g, red = cv.split(patch.astype(np.int16))
    rim = (bright & (b > g + 2) & (red >= g))[y + h // 4:y + 3 * h // 4]
    return min(rim[:, :x].sum(), rim[:, x + w:].sum()) >= 0.25 * r


def _warning_marker(frame: np.ndarray, cue: Point, aim: Point,
                    balls: list[Point], r: float) -> Point | None:
    """Identify a red contact preview only when the white guide enters its face."""
    if len(balls) < 2:
        return None
    normal = (-aim[1], aim[0])
    offsets = np.asarray(balls) - cue
    along, across = offsets @ aim, offsets @ normal
    ahead = np.flatnonzero((along > 0) & (np.abs(across) < 1.9 * r))
    if not ahead.size:
        return None
    # A marker is centered on the ray and touches the real ball in front.
    # A colored ball grazed on its shoulder is not a marker.
    i = ahead[np.argmin(along[ahead])]
    marker = balls[i]
    if abs(across[i]) > 0.2 * r or not any(
        along[j] - along[i] > 0.45 * r and 1.78 * r < dist(marker, p) < 2.22 * r
        for j, p in enumerate(balls)
    ):
        return None

    # Inspect the unmasked pixels in coordinates along the shot. The line
    # penetrates the near edge of the translucent disc. It can reappear
    # beyond the real target, showing that ball's outgoing trajectory.
    y, x = np.mgrid[-0.9:0.9:31j, -1.5:0.9:41j]
    grid = marker + r * (x[..., None] * aim + y[..., None] * normal)
    pixels = cv.remap(frame, grid.astype(np.float32), None, cv.INTER_LINEAR)
    # At small scales the line can be only one pixel wide. Rectification
    # mixes it with the cloth. Still require a continuous run into the face.
    threshold = 156 if r < 10 else 176
    bright = (pixels.min(axis=2) > threshold) & (np.abs(y) < 0.2)
    entry = (x[0] >= -1.4) & (x[0] <= -0.56)
    if bright[:, entry].any(axis=0).mean() < 0.85:
        return None

    # Keep numbered, shaded, or striped red balls. Ignore the guide itself
    # only on the incoming side so a line passing through cannot qualify.
    core = (x**2 + y**2 < 0.8**2) & ((x > 0.12) | (np.abs(y) > 0.22))
    colors = pixels[core]
    blue, green, red = median = np.median(colors, axis=0)
    if red < 160 or red - max(blue, green) < 65 or abs(blue - green) > 50:
        return None
    spread, detail = np.percentile(np.abs(colors - median).max(axis=1), [95, 99])
    return marker if spread <= 19 and detail <= 48 else None


def detect(frame: np.ndarray, radius: float | None = None, *,
           preferred_cue: Point | None = None, game_line: bool = False,
           cue_stick: bool = False) -> Detection:
    """Read a BGR uint8 crop. The default radius suits a pool table 28.5 radii tall.

    A missing cue or aim is reported as None. A recent position can break
    ties between visible white discs. It never creates a missing ball.
    With game_line enabled, only a visible white guide supplies direction.
    Enabling cue_stick as well reports a separate shaft angle in stick.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a BGR uint8 frame")
    h, w = frame.shape[:2]
    r = h / 28.5 if radius is None else float(radius)
    if not isfinite(r) or r <= 0:
        raise ValueError("Ball radius must be positive and finite")
    if min(w, h) < 2 * r or r < 2:
        return Detection(None, [], r, None)

    centers: list[Point] = []
    balls: list[Point] = []
    whites: list[Point] = []
    scores: list[float] = []
    # Sample most of the disc. A stripe or number patch may be white at the
    # center, but usually has color around its perimeter.
    y, x = np.mgrid[-5:6, -5:6]
    samples = np.stack((x, y), axis=-1)[x**2 + y**2 <= 25] * (0.90 * r / 5)
    inner = np.linalg.norm(samples, axis=1) < 0.55 * r
    for center in _centers(frame, r):
        if any(dist(point, center) < 1.62 * r for point in balls):
            continue
        xx, yy = np.rint(samples + center).astype(int).T
        pixels = frame[yy.clip(0, h - 1), xx.clip(0, w - 1)]
        neutral = (pixels.min(axis=1) >= 160) & (np.ptp(pixels, axis=1) <= 45)
        if neutral.mean() > 0.86:
            # The projected ball can overlap the cue during a close shot.
            if any(dist(p, center) < 0.65 * r for p in whites):
                continue
            whites.append(center)
            scores.append(_white_score(pixels, inner))
        elif all(dist(p, center) >= 1.62 * r for p in whites):
            balls.append(center)
        else:
            continue
        centers.append(center)

    if not whites:
        return Detection(None, balls, r, None)

    for i, point in enumerate(whites):
        if preferred_cue is not None and dist(preferred_cue, point) < 0.6 * r:
            scores[i] += 1
        if any(dist(point, p) < 2.25 * r for p in balls):
            scores[i] -= 0.2

    # The line between two white discs has no intrinsic polarity. The stick
    # extends away from the real ball, on the opposite side from the marker.
    axis = None
    toward_marker = (None,)
    if len(whites) == 2:
        a, b = whites
        separation = dist(a, b)
        axis = ((b[0] - a[0]) / separation, (b[1] - a[1]) / separation)
        reverse = (-axis[0], -axis[1])
        toward_marker = (axis, reverse)
        shafts = [_shaft_length(frame, a, axis, r), _shaft_length(frame, b, reverse, r)]
        for i, length in enumerate(shafts):
            if length >= 1.4:
                scores[i] += 5 + min(3, length)
        if scores[1] > scores[0]:
            axis = reverse
        if max(shafts) < 1.4:
            axis = None

    cue = whites[int(np.argmax(scores))]
    stick = None
    if game_line and cue_stick and len(whites) <= 2:
        # Measure the shaft independently at each possible source. A preview
        # can see wood through the cue during a close shot, but the resulting
        # angle would point away from the other disc. Reject competing sticks.
        matches = []
        for point, toward in zip(whites, toward_marker):
            aim = _shaft_aim(frame, point, r, attached=True)
            if aim is not None and (toward is None or dist(aim, toward) <= 0.18):
                matches.append((point, aim))
        if len(matches) == 1:
            cue, stick = matches[0]
    white = (_guide_mask(frame, r) if game_line else
             cv.inRange(frame, (185, 185, 185), (255, 255, 255)))
    for x, y in centers:
        cv.circle(white, (round(x), round(y)), round(1.15 * r), 0, -1)
    marker = None
    if len(whites) == 2 and (axis is None or game_line):
        marker = b if cue == a else a
        if separation > 4.8 * r:
            # Mask elliptical rims that can merge with an offset line.
            for x, y in whites:
                cv.circle(white, (round(x), round(y)), round(1.52 * r), 0, -1)
    direction = _aim_line(white, cue, r, marker, strict=game_line)
    if axis is not None and not game_line:
        mx, my = b if cue == a else a
        # A bank's projected line can end several pixels off center. When the
        # stick confirms polarity, use the two visible centers at a cushion.
        at_rail = min(mx, my, w - mx, h - my) < 1.4 * r
        if at_rail or direction is None or dist(axis, direction) > 0.1:
            direction = axis
    if len(whites) == 1 and direction is not None:
        # During placement, the only unobstructed white may be the projected
        # destination. Require both a connecting line and a shaft behind the icon.
        for point in balls:
            if not _placement_icon(frame, point, r):
                continue
            forward = _aim_line(white, point, r, cue, strict=game_line)
            if forward is not None and _shaft_length(frame, point, forward, r) >= 1.4:
                balls.remove(point)
                if game_line and cue_stick:
                    stick = _shaft_aim(frame, point, r, attached=True)
                return Detection(point, balls, r, forward, (point, cue), stick=stick)
    warning = None
    if len(whites) == 1 and direction is None and not game_line:
        direction = _shaft_aim(frame, cue, r)
    if len(whites) == 1 and direction is not None:
        warning = _warning_marker(frame, cue, direction, balls, r)
        if warning is not None:
            balls.remove(warning)
    return Detection(cue, balls, r, direction, tuple(whites), warning, stick)


def estimate_radius(frame: np.ndarray, *, tilted: bool = False) -> float:
    """Try common table proportions once during calibration, largest balls first."""
    h, w = frame.shape[:2]
    default = h / (29.6 if tilted else 28.5)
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
