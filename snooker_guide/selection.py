"""Choose the inner edges of the cushions on a single frozen screen or image."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton

from .capture import Box
from .paint import MINT, fit, image_from_bgr


class Selection(QDialog):
    def __init__(self, screen, frame: np.ndarray, initial: Box | None, capture: bool):
        super().__init__(None, Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint)
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.image = image_from_bgr(frame)
        self.size_px = frame.shape[1::-1]
        self.bounds = initial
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
        self.prompt.setText("Check inner cushions or drag to redraw" if ok
                            else "Drag a box along the inner cushions")
        for button in self.buttons[1:]:
            button.setEnabled(ok)
        self.bar.adjustSize()
        self.bar.move((self.width() - self.bar.width()) // 2, 8)
        self.update()

    def valid(self) -> bool:
        if not self.bounds:
            return False
        x, y, right, bottom = self.bounds
        return right - x >= 160 and bottom - y >= 80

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

    def mouseMoveEvent(self, event):
        if self.origin is not None:
            a, b = self.origin
            x, y = self.frame_point(event.position())
            self.bounds = min(a, x), min(b, y), max(a, x), max(b, y)
            self.refresh()

    def mouseReleaseEvent(self, event):
        self.origin = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#070d12"))
        t = self.target()
        p.drawImage(t, self.image)
        p.fillRect(t, QColor(0, 6, 10, 155))
        if self.bounds:
            x, y, right, bottom = self.bounds
            src = QRectF(x, y, right-x, bottom-y)
            scale = t.width() / self.size_px[0]
            rect = QRectF(t.x() + x*scale, t.y() + y*scale, src.width()*scale, src.height()*scale)
            p.drawImage(rect, self.image, src)
            p.setPen(QPen(QColor(MINT), 2))
            p.drawRect(rect)
            for pt in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()):
                p.fillRect(QRectF(pt.x()-4, pt.y()-4, 8, 8), QColor(MINT))
        p.end()
