"""Draw the same contact geometry in the desktop preview and live overlay."""

from math import dist

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush, QColor, QFont, QIcon, QImage, QLinearGradient, QPainter,
    QPen, QPixmap, QPolygonF, QRadialGradient,
)

from .model import Shot
from .physics import Point, Segment

COLORS = ("#f5fbff", "#61ffca", "#ffd565", "#83caff", "#f9a1eb", "#ff9b72", "#c5acff")
MINT = COLORS[1]
WARNING = "#ff9178"
NONE = Qt.PenStyle.NoPen
CLEAR = Qt.BrushStyle.NoBrush
CENTER = Qt.AlignmentFlag.AlignCenter
ROUND = Qt.PenCapStyle.RoundCap


def icon(kind: str, color="#e4edf5") -> QIcon:
    pix = QPixmap(128, 128)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(128 / 24, 128 / 24)
    p.setPen(QPen(QColor(color), 1.8, Qt.PenStyle.SolidLine, ROUND, Qt.PenJoinStyle.RoundJoin))
    if kind == "logo":
        p.setPen(NONE)
        p.setBrush(QColor(MINT))
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 7, 7)
        p.setBrush(QColor("#092827"))
        p.drawEllipse(QPointF(7, 16.8), 3.75, 3.75)
        p.drawEllipse(QPointF(17.7, 7), 3, 3)
        p.setPen(QPen(QColor("#092827"), 1.6, Qt.PenStyle.SolidLine, ROUND))
        p.drawPolyline(QPolygonF([QPointF(9, 12), QPointF(12, 5), QPointF(13.6, 5.6)]))
    elif kind == "image":
        p.drawRoundedRect(QRectF(3, 4, 18, 16), 3, 3)
        p.drawEllipse(QPointF(8.5, 9), 1.3, 1.3)
        p.drawPolyline(QPolygonF([QPointF(5, 19), QPointF(14, 11), QPointF(21, 17)]))
    elif kind == "reset":
        p.drawArc(QRectF(4, 4, 16, 16), -135 * 16, 285 * 16)
        p.drawPolyline(QPolygonF([QPointF(4, 4), QPointF(4, 9), QPointF(9, 9)]))
    elif kind == "capture":
        p.drawEllipse(QPointF(12, 12), 3.5, 3.5)
        for _ in range(4):
            p.drawPolyline(QPolygonF([QPointF(3, 8), QPointF(3, 3), QPointF(8, 3)]))
            p.translate(24, 0)
            p.rotate(90)
    else:
        p.drawLine(5, 12, 19, 12)
        if kind == "plus":
            p.drawLine(12, 5, 12, 19)
    p.end()
    return QIcon(pix)


def image_from_bgr(frame) -> QImage:
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()


def fit(area: QRectF, size: tuple[int, int]) -> QRectF:
    w, h = size
    scale = min(area.width() / w, area.height() / h)
    rect = QRectF(0, 0, w * scale, h * scale)
    rect.moveCenter(area.center())
    return rect


def _ball(p: QPainter, center: Point, r: float, color: str):
    x, y = center
    p.setPen(NONE)
    p.setBrush(QColor(0, 8, 12, 85))
    p.drawEllipse(QPointF(x + 2, y + 5), r + 2, r + 2)
    g = QRadialGradient(QPointF(x - .29 * r, y - .38 * r), 1.48 * r)
    base = QColor(color)
    g.setColorAt(0, base.lighter(138))
    g.setColorAt(.45, base)
    g.setColorAt(.82, base.darker(145))
    g.setColorAt(1, base.darker(255))
    p.setBrush(QBrush(g))
    p.drawEllipse(QPointF(x, y), r, r)
    p.setBrush(QColor(255, 255, 255, 170))
    p.drawEllipse(QPointF(x - r * .29, y - r * .47), r * .19, r * .13)


def practice_table(p: QPainter, shot: Shot):
    """Original practice layout. The playing surface spans 1200 by 600."""
    p.save()
    p.setPen(QPen(QColor("#665748"), 2))
    rail = QLinearGradient(0, -46, 0, 647)
    rail.setColorAt(0, QColor("#513e35"))
    rail.setColorAt(.25, QColor("#322821"))
    rail.setColorAt(1, QColor("#44322b"))
    p.setBrush(QBrush(rail))
    p.drawRoundedRect(QRectF(-46, -46, 1292, 692), 30, 30)
    p.setPen(QPen(QColor("#92705a"), 1))
    p.setBrush(QColor("#0b4a3c"))
    p.drawRoundedRect(QRectF(-21, -21, 1242, 642), 20, 20)
    felt = QRadialGradient(QPointF(540, 245), 780)
    felt.setColorAt(0, QColor("#1d8060"))
    felt.setColorAt(.8, QColor("#106347"))
    felt.setColorAt(1, QColor("#0c503e"))
    p.setPen(QPen(QColor("#073829"), 5))
    p.setBrush(QBrush(felt))
    p.drawRect(QRectF(0, 0, 1200, 600))
    p.setPen(QPen(QColor(230, 255, 246, 65), 1.6))
    p.drawLine(247, 0, 247, 600)
    p.drawArc(QRectF(143, 196, 208, 208), 90 * 16, 180 * 16)
    for y in (0, 600):
        for x in (0, 600, 1200):
            p.setPen(QPen(QColor("#776554"), 4))
            p.setBrush(QColor("#090f13"))
            p.drawEllipse(QPointF(x, y), 34, 34)
    p.setPen(NONE)
    p.setBrush(QColor("#e2cca5"))
    for x in (150, 300, 450, 750, 900, 1050):
        for y in (-33, 633):
            p.drawEllipse(QPointF(x, y), 3, 3)
    for y in (150, 300, 450):
        for x in (-33, 1233):
            p.drawEllipse(QPointF(x, y), 3, 3)
    shades = ["#ff4142", "#ffbd11", "#347dff", "#f13951", "#10151e", "#a860ec",
              "#ff6848", "#e83c47"]
    for i, pt in enumerate(shot.balls):
        _ball(p, pt, shot.radius, shades[i % len(shades)])
    if shot.cue:
        _ball(p, shot.cue, shot.radius, "#ffffff")
    p.restore()


def _arrow(p: QPainter, start: Point, end: Point, size: float, color: QColor):
    length = dist(start, end)
    if length < 7 * size:
        return
    a, b = QPointF(*start), QPointF(*end)
    u = (b - a) * (size / length)
    v = QPointF(-u.y(), u.x()) * .54
    mid = a + (b - a) * .58
    p.setPen(NONE)
    p.setBrush(color)
    p.drawPolygon(QPolygonF([mid + u * .72, mid - u + v, mid - u - v]))


def guides(p: QPainter, shot: Shot, path: list[Segment], marks: bool, numbers: bool):
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    r = shot.radius
    unit = max(1.0 / p.transform().m11(), min(3, r / 11))
    if marks:
        p.setPen(QPen(QColor(240, 255, 255, 165), unit, Qt.PenStyle.DotLine))
        p.setBrush(CLEAR)
        for pos in shot.balls:
            p.drawEllipse(QPointF(*pos), r + unit * 2, r + unit * 2)
    if shot.cue:
        p.setBrush(CLEAR)
        p.setPen(QPen(QColor(255, 255, 255, 195), unit))
        p.drawEllipse(QPointF(*shot.cue), r + 2 * unit, r + 2 * unit)
    for seg in path:
        color = QColor(COLORS[seg.stage % len(COLORS)])
        a, b = QPointF(*seg.start), QPointF(*seg.end)
        # Link the impact center to its target even in an already touching rack.
        if seg.target is not None and seg.stage < path[-1].stage:
            p.setPen(QPen(color, unit * 1.3, Qt.PenStyle.DotLine))
            p.drawLine(b, QPointF(*shot.balls[seg.target]))
        if dist(seg.start, seg.end) > r:
            u = (b - a) * (1 / dist(seg.start, seg.end))
            if seg.start == shot.cue or seg.start in shot.balls:
                a += u * r
            p.setPen(QPen(QColor(3, 21, 26, 110), 3.5 * unit, Qt.PenStyle.SolidLine, ROUND))
            p.drawLine(a, b)
            p.setPen(QPen(color, 1.85 * unit, Qt.PenStyle.SolidLine, ROUND))
            p.drawLine(a, b)
            _arrow(p, seg.start, seg.end, 5.8 * unit, color)
        else:
            p.setPen(QPen(color, 1.7 * unit, Qt.PenStyle.SolidLine, ROUND))
            p.drawLine(a, b)
        p.setBrush(CLEAR if seg.kind == "ball" else color)
        p.setPen(QPen(color, unit * 1.35))
        size = r if seg.kind == "ball" else 3 * unit
        p.drawEllipse(b, size, size)

    if shot.warning is not None:
        p.setBrush(CLEAR)
        p.setPen(QPen(QColor(WARNING), 1.85 * unit, Qt.PenStyle.DashLine))
        p.drawEllipse(QPointF(*shot.warning), r, r)

    # Paint markers last so they stay legible on an opening break.
    font = QFont("Segoe UI")
    font.setPixelSize(max(10, round(r * .93)))
    font.setBold(True)
    p.setFont(font)
    for seg in path:
        if seg.target is None or seg.stage == path[-1].stage:
            continue
        pos = QPointF(*shot.balls[seg.target])
        color = QColor(COLORS[(seg.stage + 1) % len(COLORS)])
        p.setBrush(CLEAR)
        p.setPen(QPen(color, 1.8 * unit))
        p.drawEllipse(pos, r + unit, r + unit)
        if numbers:
            badge = r * .64
            p.setPen(NONE)
            p.setBrush(color)
            p.drawEllipse(pos, badge, badge)
            p.setPen(QColor("#071d22"))
            p.drawText(QRectF(pos.x() - r, pos.y() - r, 2*r, 2*r), CENTER, str(seg.stage + 1))
    p.restore()
