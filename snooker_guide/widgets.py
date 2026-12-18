"""Controls and interactive still-frame canvas."""

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from .model import Shot
from .paint import fit, guides, icon, practice_table

STYLE = """
QWidget { color: #e9eff4; font-family: "Segoe UI"; font-size: 14px; }
QWidget#main { background: #0c1117; }
QLabel { background: transparent; }
QLabel#title { font-size: 23px; font-weight: 700; }
QLabel#heading { font-size: 17px; font-weight: 650; }
QLabel#caption { font-size: 12px; font-weight: 650; color: #91a4b2; letter-spacing: 1px; }
QLabel#sub { color: #9caebb; font-size: 13px; }
QLabel#status { color: #65edbd; font-weight: 600; }
QLabel#key { font-weight: 600; font-size: 12px; color: #c0d0db;
             background: #222f3b; border: 1px solid #36424a; border-radius: 5px; padding: 3px 7px; }
QFrame#panel { background: #141d26; border: 1px solid #283440; border-radius: 16px; }
QFrame#line { background: #293540; max-height: 1px; min-height: 1px; }
QPushButton { background: #1c2833; border: 1px solid #31404e; border-radius: 8px;
              padding: 8px 14px; font-weight: 600; min-height: 20px; }
QPushButton:hover { background: #293846; border-color: #516574; }
QPushButton:pressed { background: #354858; }
QPushButton:disabled { color: #61707e; background: #17212b; }
QPushButton#primary { color: #08261e; background: #61efba; border: 1px solid #61efba; }
QPushButton#primary:hover { background: #84ffd1; }
QPushButton#primary:pressed { background: #3cc396; }
QPushButton#primary:disabled { background: #315148; border-color: #315148; color: #73958c; }
QPushButton#plain { border: 1px solid transparent; background: transparent; color: #b0c1cc; padding: 5px 8px; }
QPushButton#plain:hover { background: #21303c; color: white; }
QPushButton#small { padding: 0; min-height: 0; border-radius: 6px; }
QPushButton#choice { font-size: 13px; padding: 5px 4px; }
QPushButton#choice:checked { color: #76ffcf; border-color: #308c72; background: #143831; }
QPushButton#switch { background: #354450; border: 0; border-radius: 10px; padding: 0; }
QPushButton#switch:checked { background: #61efba; }
QToolTip { color: #e9eff4; background: #192832; border: 1px solid #36424a; padding: 4px; }
QMessageBox { background: #141d26; }
"""


def label(text, style=""):
    item = QLabel(text)
    item.setObjectName(style)
    return item


def button(text, slot=None, glyph=None, style="", tip=""):
    item = QPushButton(text)
    item.setObjectName(style)
    if glyph:
        item.setIcon(icon(glyph, "#0a2924" if style == "primary" else "#ccdce7"))
        item.setIconSize(QSize(17, 17))
    if slot is not None:
        item.clicked.connect(slot)
    item.setCursor(Qt.CursorShape.PointingHandCursor)
    item.setToolTip(tip)
    return item


def panel(padding=20):
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(padding, padding, padding, padding)
    layout.setSpacing(12)
    return frame, layout


def rule():
    line = QFrame()
    line.setObjectName("line")
    return line


def row(layout, *items, gap=9):
    h = QHBoxLayout()
    h.setSpacing(gap)
    for item in items:
        if item is None:
            h.addStretch()
        else:
            h.addWidget(item)
    layout.addLayout(h)
    return h


class Toggle(QPushButton):
    def __init__(self, name, checked):
        super().__init__()
        self.setObjectName("switch")
        self.setAccessibleName(name)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(36, 20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#0c3530" if self.isChecked() else "#c1ccd3"))
        p.drawEllipse(QRectF(19 if self.isChecked() else 3, 3, 14, 14))
        p.end()


class Stepper(QWidget):
    changed = Signal()

    def __init__(self, name, value, limit, *, radius=False, minimum=0, suffix=""):
        super().__init__()
        self.setFixedSize(114, 29)
        self.value, self.limit, self.radius = value, limit, radius
        self.minimum, self.suffix = minimum, suffix
        self.display = label("")
        self.display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.display.setFixedWidth(54)
        self.minus = button("", lambda: self.set(self.value - 1), "minus", "small")
        self.plus = button("", lambda: self.set(self.value + 1), "plus", "small")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        for item, action in ((self.minus, "Decrease"), (self.plus, "Increase")):
            item.setFixedSize(29, 29)
            item.setAccessibleName(f"{action} {name}")
            item.setAutoRepeat(True)
        for item in (self.minus, self.display, self.plus):
            layout.addWidget(item)
        self.set(value)

    def set(self, value):
        floor = 3 if self.radius and value else self.minimum
        self.value = max(floor, min(self.limit, value))
        self.minus.setEnabled(self.value > floor)
        self.plus.setEnabled(self.value < self.limit)
        text = f"{self.value}{self.suffix}"
        if self.radius:
            text = f"{self.value} px" if self.value else "Auto"
        self.display.setText(text)
        self.changed.emit()


class Canvas(QWidget):
    edited = Signal()
    cue_placed = Signal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(400, 230)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.shot: Shot | None = None
        self.image = QImage()
        self.path = []
        self.marks, self.numbers = False, True

    def area(self):
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if not self.image.isNull():
            return fit(area, self.shot.size)
        outer = fit(area, (1300, 700))
        margin = outer.width() * (50 / 1300)
        return outer.adjusted(margin, margin, -margin, -margin)

    def paintEvent(self, event):
        if self.shot is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = self.area()
        p.translate(rect.topLeft())
        p.scale(rect.width() / self.shot.size[0], rect.height() / self.shot.size[1])
        if self.image.isNull():
            practice_table(p, self.shot)
        else:
            p.drawImage(0, 0, self.image)
        guides(p, self.shot, self.path, self.marks, self.numbers)
        p.end()

    def adjust(self, event, drag=False):
        rect = self.area()
        pos = event.position()
        if not rect.contains(pos):
            return
        at = ((pos.x() - rect.x()) * self.shot.size[0] / rect.width(),
              (pos.y() - rect.y()) * self.shot.size[1] / rect.height())
        if not drag and event.button() == Qt.MouseButton.RightButton:
            self.shot.edit(at, cue=False)
            self.marks = True
        elif not drag and (event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                           or self.shot.cue is None):
            self.shot.edit(at, cue=True)
            self.cue_placed.emit()
        else:
            self.shot.aim(at)
        self.edited.emit()

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self.adjust(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.adjust(event, drag=True)
