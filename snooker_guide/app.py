"""Snooker Guide desktop editor and live capture workflow."""

import sys
from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QImage, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QHBoxLayout,
    QLabel, QMessageBox, QVBoxLayout, QWidget,
)

from . import __version__
from .capture import Overlay, Region, snapshot
from .corners import auto_corners, tilted_pool
from .model import demo
from .paint import COLORS, icon, image_from_bgr
from .projection import TableView
from .selection import Selection
from .table import find_table
from .tracking import CueTracker, LiveAim
from .vision import estimate_radius
from .widgets import STYLE, Canvas, Stepper, Toggle, button, label, panel, row, rule


class Editor(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("main")
        self.setWindowTitle(f"Snooker Guide  {__version__}")
        self.setWindowIcon(icon("logo"))
        available = self.screen().availableGeometry()
        self.resize(min(1190, available.width() - 24), min(738, available.height() - 65))
        self.setAcceptDrops(True)
        self.frame = self.crop = self.bounds = None
        self.quad = self.anchor = None
        self.overlay = self.region = self.display = None
        self.mode = "Practice table"
        self.aim_mode = "auto"
        self.manual = False
        self.estimate = None
        self._build()
        self.reset()

    def _build(self):
        column = QVBoxLayout(self)
        column.setContentsMargins(26, 20, 26, 23)
        column.setSpacing(19)
        logo = QLabel()
        logo.setPixmap(icon("logo").pixmap(38, 38))
        self.practice = button("Practice table", self.show_demo, style="plain")
        self.resume = button("Resume live", self.go_live)
        self.resume.hide()
        row(column, logo, label("Snooker Guide", "title"), None, self.practice, self.resume,
            button("  Open image", self.open_image, "image"),
            button("  Capture table", self.capture, "capture", "primary",
                   "Hide the editor and select a table on this display."))
        content = QHBoxLayout()
        column.addLayout(content, 1)
        content.setSpacing(17)
        board, layout = panel(20)
        content.addWidget(board, 1)
        self.heading = label("", "heading")
        self.count = label("", "sub")
        self.reselect = button("  Set corners", self.reframe, "capture", "plain")
        row(layout, self.heading, self.count, None, self.reselect,
            button(" Reset shot", self.reset, "reset", "plain"))
        self.canvas = Canvas()
        self.canvas.edited.connect(self.edited)
        self.canvas.cue_placed.connect(self.anchor_cue)
        QShortcut("Left", self, activated=lambda: self.nudge(-0.05))
        QShortcut("Right", self, activated=lambda: self.nudge(0.05))
        QShortcut("Shift+Left", self, activated=lambda: self.nudge(-0.005))
        QShortcut("Shift+Right", self, activated=lambda: self.nudge(0.005))
        self.canvas.setToolTip("Left / right arrows adjust aim by 0.05°. Hold Shift for 0.005°.")
        layout.addWidget(self.canvas, 1)
        self.status = label("", "status")
        self.source = label("", "sub")
        row(layout, self.status, None, self.source)
        layout.addSpacing(2)
        layout.addWidget(rule())
        layout.addSpacing(2)
        row(layout, label("Click / drag", "key"), label("Aim", "sub"), None,
            label("Shift + click", "key"), label("Place cue", "sub"), None,
            label("Right-click", "key"), label("Add or remove ball", "sub"))

        side, settings = panel()
        side.setFixedWidth(281)
        content.addWidget(side)
        settings.setSpacing(12)
        settings.addWidget(label("Guide settings", "heading"))
        settings.addSpacing(2)
        self.contacts = Stepper("chain depth", 4, 6)
        self.bounces = Stepper("cushion rebounds", 1, 4)
        self.rail = Stepper("rail response", 76, 100, minimum=1, suffix="%")
        self.radius = Stepper("ball radius", 0, 150, radius=True)
        self.contacts.setToolTip("How many struck balls to follow. Zero shows just the cue line.")
        self.bounces.setToolTip("Total cushion reflections along the entire shot.")
        self.rail.setToolTip("100% gives equal angles. Lower values send the ball closer "
                             "to the rail after a bounce. Hold + or − to adjust.")
        row(settings, label("Chain depth"), None, self.contacts)
        row(settings, label("Rebounds"), None, self.bounces)
        row(settings, label("Rail response"), None, self.rail)
        self.auto = button("Auto", self.auto_radius, style="plain")
        self.auto.setToolTip("Estimate ball radius from the table and run detection again.")
        row(settings, label("Radius"), self.auto, None, self.radius, gap=2)
        self.radius.setToolTip("Adjust in table pixels. Changing radius runs detection again.")
        self.marks = Toggle("Ball outlines", False)
        self.numbers = Toggle("Number hits", True)
        row(settings, label("Ball outlines"), None, self.marks)
        row(settings, label("Number hits"), None, self.numbers)
        settings.addStretch()
        settings.addWidget(rule())
        settings.addWidget(label("LIVE AIM", "caption"))
        self.auto_line = button("Auto line", style="choice",
                                tip="Follow the line or cue stick, with pointer aim on the table.")
        self.game_line = button("Game line", style="choice",
                                tip="Follow the game's white line and extend its target guide when visible.")
        self.pointer = button("Pointer", style="choice",
                              tip="Aim at the mouse, including outside the table.")
        group = QButtonGroup(self)
        for choice in (self.auto_line, self.game_line, self.pointer):
            choice.setCheckable(True)
            group.addButton(choice)
        row(settings, self.auto_line, self.game_line, self.pointer, gap=4)
        self.stick_label = label("Cue stick")
        self.cue_stick = Toggle("Cue stick", True)
        self.cue_stick.setToolTip("Use the visible cue stick when there is no current or held line.")
        row(settings, self.stick_label, None, self.cue_stick)
        self.cue_stick.toggled.connect(self.change_stick)
        self.hint = label("", "sub")
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(38)
        settings.addWidget(self.hint)
        group.buttonToggled.connect(self.change_aim_mode)
        self.auto_line.setChecked(True)
        settings.addStretch()
        settings.addWidget(rule())
        settings.addWidget(label("SHOT PATH", "caption"))
        steps = QHBoxLayout()
        steps.setSpacing(0)
        for i, title in enumerate(["Cue", "1", "2", "3", "4", "5", "6"]):
            if i:
                steps.addStretch()
            entry = label(title)
            entry.setAlignment(Qt.AlignmentFlag.AlignCenter)
            entry.setFixedWidth(40 if i == 0 else 24)
            entry.setStyleSheet(f"color: {COLORS[i]}; font-weight: 600; "
                                f"border-top: 3px solid {COLORS[i]}; padding-top: 5px;")
            steps.addWidget(entry)
        settings.addLayout(steps)
        self.marks.toggled.connect(self.refresh)
        self.numbers.toggled.connect(self.refresh)
        self.contacts.changed.connect(self.refresh)
        self.bounces.changed.connect(self.refresh)
        self.rail.changed.connect(self.refresh)
        self.radius.changed.connect(self.reset)

    def change_aim_mode(self, choice, checked):
        if not checked:
            return
        was_game = self.aim_mode == "game"
        self.stick_label.setVisible(choice is self.game_line)
        self.cue_stick.setVisible(choice is self.game_line)
        if choice is self.game_line:
            self.aim_mode = "game"
            self.stick_hint()
        elif choice is self.auto_line:
            self.aim_mode = "auto"
            self.hint.setText("Follow the line or stick. Hold aim over off-table controls.")
        else:
            self.aim_mode = "pointer"
            self.hint.setText("Always aim from the cue ball toward the pointer on screen.")
        if self.crop is not None and not self.manual and was_game != (self.aim_mode == "game"):
            self.read_frame()

    def stick_hint(self):
        if self.cue_stick.isChecked():
            self.hint.setText("Use the stick only when no white line is visible or held.")
        else:
            self.hint.setText("Follow the game’s white line. Hold for up to "
                              f"{LiveAim.GAME_LINE_HOLD_SECONDS:g} s when it fades.")

    def change_stick(self):
        if self.aim_mode == "game":
            self.stick_hint()
            if self.crop is not None and not self.manual:
                self.read_frame()

    def auto_radius(self):
        self.estimate = None
        if self.crop is not None:
            quad = self.region.view.quad if self.region is not None else self.quad
            self.estimate = estimate_radius(self.crop, tilted=tilted_pool(quad))
        self.radius.set(round(self.estimate) if self.estimate else 0)

    def radius_value(self):
        if self.crop is None:
            return None
        if self.estimate and self.radius.value == round(self.estimate):
            return self.estimate
        return self.radius.value

    def show_demo(self):
        self.frame = self.bounds = self.crop = self.region = None
        self.resume.hide()
        self.mode = "Practice table"
        self.radius.set(0)

    def edited(self):
        self.manual = True
        if self.canvas.marks:
            self.marks.setChecked(True)
        self.refresh()

    def anchor_cue(self):
        if self.region is not None:
            self.anchor = self.canvas.shot.cue

    def nudge(self, degrees):
        shot = self.canvas.shot
        if shot.direction is not None:
            shot.warning = shot.marker = shot.object_guide = None
            shot.from_stick = False
            angle = radians(degrees)
            x, y = shot.direction
            shot.direction = x*cos(angle) - y*sin(angle), x*sin(angle) + y*cos(angle)
            self.edited()

    def reset(self):
        self.manual = False
        self.anchor = None
        self.read_frame()

    def read_frame(self):
        if self.crop is None:
            self.canvas.shot = demo()
            self.canvas.image = QImage()
        else:
            tracker = CueTracker(self.anchor, game_line=self.aim_mode == "game",
                                 cue_stick=self.cue_stick.isChecked())
            self.canvas.shot = tracker.shot(self.crop, self.radius_value())
            self.canvas.image = image_from_bgr(self.crop)
        self.refresh()

    def refresh(self):
        board = self.canvas
        shot = board.shot
        practice = self.crop is None
        self.heading.setText(self.mode)
        n_balls = len(shot.balls)
        self.count.setText(f"  {n_balls} object ball{'s' if n_balls != 1 else ''}")
        self.reselect.setVisible(self.frame is not None)
        self.practice.setVisible(not practice)
        self.radius.setEnabled(not practice)
        self.auto.setEnabled(not practice)
        if practice:
            self.radius.display.setText("21 px")
        board.marks = self.marks.isChecked()
        board.numbers = self.numbers.isChecked()
        board.path = shot.path(self.contacts.value, self.bounces.value, self.rail.value / 100)
        if shot.cue is None:
            status = "Click the cue ball to place it"
        elif not board.path:
            status = "Click on the table to aim"
        else:
            n = board.path[-1].stage
            end = {"rail": "Cushion", "pocket": "Pocket", "ball": "Depth limit"}
            status = f"{n} hit{'s' if n != 1 else ''} shown   /   {end[board.path[-1].kind]}"
        self.status.setText(status)
        if self.anchor is not None:
            self.source.setText("Cue set for live tracking")
        elif shot.warning is not None:
            self.source.setText("Red marker · Check target")
        elif not shot.direction:
            strict = self.aim_mode == "game" and not self.cue_stick.isChecked()
            self.source.setText("Waiting for line" if strict else "Waiting for aim")
        elif self.manual:
            self.source.setText("Manual aim")
        elif shot.from_stick:
            self.source.setText("Cue stick")
        elif not practice and self.aim_mode == "game":
            self.source.setText("Both lines detected" if shot.object_guide else "Game line")
        else:
            self.source.setText("Sample shot" if practice else "Aim detected")
        board.update()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.load(event.mimeData().urls()[0].toLocalFile())

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open table image", "",
                                              "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if path:
            self.load(path)

    def load(self, path):
        try:
            frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[0] < 80 or frame.shape[1] < 160:
                raise ValueError("Choose an image at least 160 by 80 pixels.")
            bounds = find_table(frame)
            corners = None
            if not bounds:
                bounds = (0, 0, frame.shape[1], frame.shape[0])
                chosen = Selection(self.screen(), frame, bounds, False)
                if not chosen.exec():
                    return
                bounds = chosen.bounds
                corners = chosen.corners
            self.use_image(frame, bounds, "Image", corners)
        except (OSError, ValueError, cv2.error) as exc:
            self.alert(f"Cannot read image. {exc}")

    def use_image(self, frame, bounds, mode, corners=None):
        self.quad = corners or auto_corners(frame, bounds)
        view = TableView(self.quad)
        self.mode, self.frame, self.bounds = mode, frame, bounds
        self.region = None
        self.resume.hide()
        self.crop = view.extract(frame)
        self.auto_radius()

    def reframe(self):
        chosen = Selection(self.screen(), self.frame, self.bounds, False, self.quad)
        if chosen.exec():
            self.use_image(self.frame, chosen.bounds, self.mode, chosen.corners)

    def alert(self, message):
        QMessageBox.warning(self, "Snooker Guide", str(message))

    def capture(self):
        self.capture_screen = self.screen()
        self.hide()
        QTimer.singleShot(350, self.choose_region)

    def choose_region(self):
        try:
            frame, monitor = snapshot(self.capture_screen)
            chosen = Selection(self.capture_screen, frame, find_table(frame), True)
            if chosen.exec() == QDialog.DialogCode.Accepted:
                self.display = self.capture_screen
                view = TableView(chosen.corners)
                region = Region.create(monitor, self.display, view.bounds, view)
                # Only the selected rectangle is retained after calibration.
                crop = view.extract(frame)
                self.mode, self.crop = "Screen capture", crop
                self.frame = self.bounds = None
                self.region = region
                self.resume.show()
                self.auto_radius()
                if chosen.live:
                    self.go_live()
                    return
        except Exception as exc:
            self.show()
            self.alert(exc)
        self.show()
        self.activateWindow()

    def go_live(self):
        if self.region is None or self.overlay:
            return
        self.showMinimized()
        QTimer.singleShot(300, self.start_overlay)

    def start_overlay(self):
        if not self.isMinimized() or self.region is None or self.overlay:
            return
        try:
            self.overlay = Overlay(self.display, self.region, self.radius_value(),
                                   contacts=self.contacts.value, bounces=self.bounces.value,
                                   rail_response=self.rail.value / 100,
                                   marks=self.marks.isChecked(), numbers=self.numbers.isChecked(),
                                   mode=self.aim_mode, anchor=self.anchor,
                                   cue_stick=self.cue_stick.isChecked())
            self.overlay.stopped.connect(self.freeze)
            self.overlay.start()
        except Exception as exc:
            self.freeze()
            self.alert(exc)

    def freeze(self):
        overlay, self.overlay = self.overlay, None
        error = ""
        if overlay:
            overlay.stopped.disconnect(self.freeze)
            overlay.stop()
            error = overlay.reader.error
            if overlay.current:
                self.anchor = overlay.reader.tracker.anchor
                self.crop, self.canvas.shot, self.manual = overlay.current
                self.canvas.image = image_from_bgr(self.crop)
                self.mode = "Frozen frame"
                self.refresh()
            overlay.deleteLater()
        self.showNormal()
        self.raise_()
        self.activateWindow()
        if error:
            self.alert(error)

    def changeEvent(self, event):
        if (event.type() == QEvent.Type.WindowStateChange and self.overlay
                and not self.isMinimized()):
            self.freeze()
        super().changeEvent(event)

    def closeEvent(self, event):
        if self.overlay:
            self.overlay.stopped.disconnect(self.freeze)
            self.overlay.stop()
        super().closeEvent(event)


def main():
    # Avoid waking a pool of workers for each small live detection pass.
    cv2.setNumThreads(1)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    editor = Editor()
    if sys.argv[1:] == ["--self-test"]:
        # Exercise bundled Qt plugins, NumPy and OpenCV without taking a screenshot.
        frame = np.full((400, 800, 3), (40, 104, 34), np.uint8)
        cv2.circle(frame, (640, 200), 14, (230, 218, 226), -1)
        cv2.line(frame, (658, 200), (799, 200), (151, 170, 199), 5)
        cv2.circle(frame, (328, 200), 14, (240, 247, 240), -1)
        cv2.circle(frame, (300, 200), 14, (11, 17, 224), -1)
        cv2.line(frame, (620, 200), (334, 200), (250, 250, 250), 3)
        corners = ((27, 14), (813, 14), (828, 414), (12, 414))
        base = np.float32([(0, 0), (800, 0), (800, 400), (0, 400)])
        tilt = cv2.getPerspectiveTransform(base, np.float32(corners))
        tilted = cv2.warpPerspective(frame, tilt, (840, 428))
        editor.use_image(tilted, (12, 14, 828, 414), "Self-test", corners)
        ok = (editor.canvas.path and editor.canvas.path[0].kind == "ball"
              and editor.canvas.shot.cue[0] > 630 and editor.canvas.shot.direction[0] < -.99)
        cv2.circle(frame, (328, 200), 14, (47, 71, 218), -1)
        cv2.line(frame, (620, 200), (334, 200), (250, 250, 250), 2)
        editor.use_image(frame, (0, 0, 800, 400), "Marker test")
        ok = (ok and editor.canvas.shot.warning is not None
              and len(editor.canvas.shot.balls) == 1 and editor.canvas.path[0].target == 0)
        cv2.line(frame, (284, 200), (200, 200), (250, 250, 250), 2)
        editor.game_line.click()
        editor.use_image(frame, (0, 0, 800, 400), "Game line test")
        shot = editor.canvas.shot
        ok = (ok and shot.warning is not None and shot.object_guide is not None
              and not shot.from_stick and shot.object_guide[1][0] < -.99
              and editor.canvas.path[0].target == 0)
        frame[:, :625] = (40, 104, 34)
        editor.use_image(frame, (0, 0, 800, 400), "Cue stick test")
        shot = editor.canvas.shot
        ok = ok and shot.from_stick and shot.direction[0] < -.99
        editor.cue_stick.click()
        ok = ok and editor.canvas.shot.direction is None
        sys.exit(0 if ok and not editor.grab().isNull() else 1)
    editor.show()
    if len(sys.argv) == 2 and Path(sys.argv[1]).is_file():
        editor.load(sys.argv[1])
    sys.exit(app.exec())
