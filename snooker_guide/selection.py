"""Choose the inner edges of the cushions on a single frozen screen or image."""

from math import dist

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton

from .corners import find_corners
from .paint import MINT, fit, image_from_bgr
from .projection import Box, Quad, rectangle, valid


class Selection(QDialog):
    def __init__(self, screen, frame: np.ndarray, initial: Box | None, capture: bool,
                 corners: Quad | None = None):
        super().__init__(None, Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint)
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.image = image_from_bgr(frame)
        self.size_px = frame.shape[1::-1]
        self.bounds = initial
        self.corners = corners or (find_corners(frame, initial) if initial else None)
        self.handle = None
        self.live = False
        self.origin = None
        self.capture = capture
        self.bar = QFrame(self)
        self.bar.setObjectName("panel")
        self.bar.setCursor(Qt.CursorShape.ArrowCursor)
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(16, 10, 12, 10)
        row.setSpacing(12)
        self.prompt = QLabel()
        row.addWidget(self.prompt)
        self.buttons = []
        for name, action in [("Esc   Cancel", self.reject),
                             ("Space   Still frame" if capture else "Enter   Apply", self.accept)]:
            button = QPushButton(name)
            button.setAutoDefault(False)
            button.clicked.connect(action)
            row.addWidget(button)
            self.buttons.append(button)
        if capture:
            button = QPushButton("Enter   Live guide")
            button.setAutoDefault(False)
            button.clicked.connect(self.start_live)
            row.addWidget(button)
            self.buttons.append(button)
        self.buttons[-1].setObjectName("primary")
        for button in self.buttons:
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh()

    def target(self):
        return fit(QRectF(self.rect()), self.size_px)

    def refresh(self):
        ok = self.valid()
        self.prompt.setText("Drag corners to the inner cushions" if ok
                            else "Drag a box along the inner cushions")
        for button in self.buttons[1:]:
            button.setEnabled(ok)
        self.bar.adjustSize()
        self.bar.move((self.width() - self.bar.width()) // 2, 8)
        self.update()

    def valid(self) -> bool:
        return bool(self.bounds and valid(self.corners or rectangle(self.bounds)))

    def start_live(self):
        self.live = True
        self.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
        elif self.valid() and event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
            self.live = self.capture
            self.accept()
        elif self.valid() and event.key() == Qt.Key.Key_Space:
            self.accept()

    def resizeEvent(self, event):
        self.refresh()

    def frame_point(self, pos: QPointF):
        t = self.target()
        w, h = self.size_px
        return (max(0, min(w, round((pos.x() - t.x()) * w / t.width()))),
                max(0, min(h, round((pos.y() - t.y()) * h / t.height()))))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.origin = self.frame_point(event.position())
            if self.corners:
                for i, corner in enumerate(self.corners):
                    if dist(self.origin, corner) * self.target().width() / self.size_px[0] < 18:
                        self.handle = i
                        break

    def mouseMoveEvent(self, event):
        if self.origin is not None:
            a, b = self.origin
            x, y = self.frame_point(event.position())
            if self.handle is not None:
                pts = list(self.corners)
                pts[self.handle] = (x, y)
                self.corners = tuple(pts)
            else:
                self.bounds = min(a, x), min(b, y), max(a, x), max(b, y)
                self.corners = rectangle(self.bounds)
            self.refresh()

    def mouseReleaseEvent(self, event):
        self.origin = None
        self.handle = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#070d12"))
        t = self.target()
        p.drawImage(t, self.image)
        p.fillRect(t, QColor(0, 6, 10, 155))
        if self.corners:
            scale = t.width() / self.size_px[0]
            polygon = QPolygonF([t.topLeft() + QPointF(x*scale, y*scale)
                                 for x, y in self.corners])
            path = QPainterPath()
            path.addPolygon(polygon)
            p.save()
            p.setClipPath(path)
            p.drawImage(t, self.image)
            p.restore()
            p.setPen(QPen(QColor(MINT if self.valid() else "#ff9168"), 2))
            p.drawPolygon(polygon)
            p.setBrush(QColor("#0c1117"))
            for pt in polygon:
                p.drawEllipse(pt, 7, 7)
        p.end()
