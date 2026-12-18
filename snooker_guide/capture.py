"""Capture a user-selected rectangle and display a click-through Windows guide."""

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from mss import MSS
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QPainter
from PySide6.QtWidgets import QWidget

from .paint import CENTER, MINT, WARNING, guides
from .projection import Box, TableView, rectangle
from .tracking import CueTracker, LiveAim

HOTKEY_ID = 307
WM_HOTKEY = 0x0312
WDA_EXCLUDEFROMCAPTURE = 0x11


@dataclass(frozen=True)
class Region:
    """Absolute physical screen pixels and the matching local Qt rectangle."""

    box: Box
    rect: QRectF
    view: TableView

    @classmethod
    def create(cls, monitor: dict, screen, bounds: Box, view: TableView | None = None) -> "Region":
        view = view or TableView(rectangle(bounds))
        bounds = view.bounds
        x0, y0, x1, y1 = bounds
        sx = screen.geometry().width() / monitor["width"]
        sy = screen.geometry().height() / monitor["height"]
        left, top = monitor["left"], monitor["top"]
        return cls((left + x0, top + y0, left + x1, top + y1),
                   QRectF(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy), view)

    def scales(self):
        x0, y0, x1, y1 = self.box
        return self.rect.width() / (x1-x0), self.rect.height() / (y1-y0)

    def table_point(self, pos: QPointF):
        sx, sy = self.scales()
        local = pos - self.rect.topLeft()
        pt = self.view.to_pointer.map(QPointF(local.x() / sx, local.y() / sy))
        return pt.x(), pt.y()

    def apply(self, painter: QPainter):
        painter.translate(self.rect.topLeft())
        painter.scale(*self.scales())
        painter.setWorldTransform(self.view.to_screen, True)


def grab(camera: MSS, box: Box | dict) -> np.ndarray:
    return cv2.cvtColor(np.asarray(camera.grab(box)), cv2.COLOR_BGRA2BGR)


def snapshot(screen) -> tuple[np.ndarray, dict]:
    with MSS() as camera:
        geo = screen.geometry()
        monitor = next((m for m in camera.monitors[1:]
                        if (m["left"], m["top"]) == (geo.x(), geo.y())), None)
        if monitor is None:
            raise RuntimeError("Could not match this display. Try the primary monitor.")
        return grab(camera, monitor), monitor


class Reader(QThread):
    """Keep only the last result so a slow painter never builds a frame queue."""

    def __init__(self, region: Region, radius: float | None, anchor=None, *,
                 game_line=False, cue_stick=False):
        super().__init__()
        self.region, self.radius = region, radius
        self.tracker = CueTracker(anchor, game_line=game_line, cue_stick=cue_stick)
        self.latest = None
        self.error = ""

    def run(self):
        try:
            with MSS() as camera:
                while not self.isInterruptionRequested():
                    start = monotonic()
                    crop = grab(camera, self.region.box)
                    frame = self.region.view.rectify(crop)
                    shot = self.tracker.shot(frame, self.radius)
                    self.latest = (frame, shot, start)
                    self.msleep(max(1, round(1000 * (start + 1/24 - monotonic()))))
        except Exception as exc:
            self.error = str(exc) or "Screen capture stopped."


class Overlay(QWidget):
    stopped = Signal()

    def __init__(self, screen, region: Region, radius: float | None, *,
                 contacts: int, bounces: int, marks: bool, numbers: bool,
                 mode: Literal["auto", "game", "pointer"],
                 anchor=None, rail_response: float = 1.0, cue_stick: bool = True):
        flags = Qt.WindowType
        super().__init__(None, flags.Tool | flags.FramelessWindowHint |
                         flags.WindowStaysOnTopHint | flags.WindowTransparentForInput |
                         flags.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.region = region
        self.contacts, self.bounces = contacts, bounces
        self.rail_response = rail_response
        self.marks, self.numbers, self.mode = marks, numbers, mode
        self.reader = Reader(region, radius, anchor, game_line=mode == "game", cue_stick=cue_stick)
        self.aim = LiveAim(game_line=mode == "game")
        self.reader.finished.connect(self.stopped)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.registered = False
        self.current = None

    def start(self):
        if sys.platform != "win32" or sys.getwindowsversion().build < 19041:
            raise RuntimeError("Live overlay needs Windows 10 version 2004 or newer.")
        self.show()
        hwnd = wintypes.HWND(int(self.winId()))
        api = ctypes.windll.user32
        # Keep the guide itself out of subsequent captures to prevent feedback.
        if not api.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            raise RuntimeError("Windows could not exclude the guide from capture. Use a still frame.")
        if not api.RegisterHotKey(hwnd, HOTKEY_ID, 0x4000, 0x77):  # MOD_NOREPEAT, F8
            raise RuntimeError("F8 is already in use. Free it to use the live guide.")
        self.registered = True
        self.reader.start()
        self.timer.start(33)

    def nativeEvent(self, event_type, message):
        if sys.platform == "win32":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                QTimer.singleShot(0, self.stopped.emit)
                return True, 0
        return super().nativeEvent(event_type, message)

    def stop(self):
        self.timer.stop()
        if self.registered:
            ctypes.windll.user32.UnregisterHotKey(wintypes.HWND(int(self.winId())), HOTKEY_ID)
            self.registered = False
        self.reader.requestInterruption()
        self.reader.wait()
        self.hide()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        status = "Finding cue ball"
        result = self.reader.latest
        if result:
            frame, original, captured = result
            cursor = (0, 0)
            if self.mode != "game":
                cursor = self.region.table_point(QPointF(self.mapFromGlobal(QCursor.pos())))
            shot, source = self.aim.resolve(
                original, cursor, pointer=self.mode == "pointer",
                captured=captured, now=monotonic(),
            )
            if shot.cue:
                status = {
                    "auto": "Red marker" if shot.warning is not None else "Aim locked",
                    "game": "Game line" if shot.object_guide is None else "Both lines",
                    "stick": "Cue stick",
                    "held": ("Stick held" if shot.from_stick else
                             "Line held" if self.mode == "game" else "Aim held"),
                    "pointer": "Pointer aim",
                    "waiting": ("Waiting for line" if self.mode == "game"
                                and not self.reader.tracker.cue_stick else "Waiting for aim"),
                }[source]
                if self.mode == "game" and shot.warning is not None:
                    status = "Red marker" if source == "game" else "Red marker held"
                status += f"    {len(shot.balls)} objects"
            self.current = frame, shot, source == "pointer"
            p.save()
            self.region.apply(p)
            path = shot.path(self.contacts, self.bounces, self.rail_response)
            guides(p, shot, path, self.marks, self.numbers)
            p.restore()
        pill = QRectF((self.width() - 384) / 2, 12, 384, 32)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(9, 18, 24, 228))
        p.drawRoundedRect(pill, 16, 16)
        p.setPen(QColor(WARNING if result and shot.warning is not None else MINT))
        p.drawText(pill, CENTER, f"LIVE     {status}     ·     F8  Freeze & exit")
        p.end()
