"""Interactive viewer. Playback settings affect presentation only."""

from __future__ import annotations

import math
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QToolButton, QToolTip, QWidget

from .panel import (
    INK,
    MONO,
    PAPER,
    Decision,
    game_image,
    header,
    inspector,
    picture,
    polygon,
    text,
    wing,
)


def icon(name):
    sheet = QPixmap(48, 48)
    sheet.fill(Qt.transparent)
    p = QPainter(sheet)
    p.scale(2, 2)
    p.setRenderHint(QPainter.Antialiasing)
    white = "#f5f4ee"
    p.setPen(QPen(QColor(white), 1.8))
    if name == "pause":
        for x in (5, 14):
            p.fillRect(x, 4, 5, 16, QColor(white))
    elif name == "play":
        polygon(p, [(6, 3), (21, 12), (6, 21)], white)
    elif name == "step":
        polygon(p, [(4, 5), (16, 12), (4, 19)], white)
        p.fillRect(17, 5, 3, 14, QColor(white))
    elif name == "camera":
        p.drawRoundedRect(QRectF(2, 6, 20, 15), 2, 2)
        p.drawEllipse(QPointF(12, 13.5), 4, 4)
        p.drawLine(8, 3, 16, 3)
    elif name == "panel":
        p.drawRoundedRect(QRectF(2, 4, 20, 16), 1, 1)
        p.drawLine(15, 4, 15, 20)
    elif name == "full":
        p.translate(12, 12)
        for _ in range(4):
            p.drawLine(-9, -9, -9, -4)
            p.drawLine(-9, -9, -4, -9)
            p.rotate(90)
    elif name == "wing":
        p.scale(0.56, 0.56)
        wing(p, 0, 7)
    p.end()
    return QIcon(sheet)


class Player(QWidget):
    """A resizable game screen and an optional read-only input display."""

    def __init__(self, name, folder, speed):
        super().__init__()
        self.name, self.folder, self.speed = name, Path(folder), speed
        self.paused = self.stepping = self.closed = False
        self.frame = 0
        self.decision = None
        self.screen_image = QImage()
        self.inspect = True
        self.setWindowTitle(f"Hercules  —  {name}")
        self.setWindowIcon(icon("wing"))
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(780, 472)
        available = self.screen().availableGeometry()
        scale = min(1.5, available.width() * 0.92 / 984, available.height() * 0.9 / 592)
        self.resize(round(984 * scale), round(592 * scale))
        self.setStyleSheet("""
            QToolButton { color: #e5e5df; border: 2px solid transparent; border-radius: 3px; }
            QToolButton:hover { background-color: #3b3f41; }
            QToolButton:checked { background-color: #555a5b; color: white; }
            QToolButton:pressed { background-color: #62686a; }
            QToolButton:focus { border-color: #eeaa72; }
            QToolButton#toggle { background-color: #dc4418; }
            QToolButton#toggle:hover { background-color: #f35523; }
            QToolTip { background: #202223; color: white; padding: 5px; border: 0; }
        """)
        self.controls = []
        self.toggle = self.button("Pause", "pause", self.pause, "Space")
        self.toggle.setObjectName("toggle")
        self.next = self.button("Finish one decision", "step", self.step, "Right")
        self.next.setEnabled(False)
        self.speeds = {}
        for value in sorted({0.5, 1, 2, 4, speed}):
            key = str(int(value)) if value in (1, 2, 4) else None
            button = self.button(
                f"Play at {value:g}×", None, lambda v=value: self.set_speed(v), key
            )
            button.setText(f"{value:g}×")
            button.setCheckable(True)
            self.speeds[value] = button
        self.set_speed(speed)
        self.panel = self.button("Toggle input panel", "panel", self.toggle_panel, "I")
        self.capture = self.button("Save screenshot", "camera", self.save, "S")
        self.full = self.button("Full screen", "full", self.fullscreen, "F")
        for key, action in (("Q", self.close), ("Esc", self.escape), ("F11", self.fullscreen)):
            QShortcut(key, self, activated=action).setAutoRepeat(False)

    def button(self, name, symbol, action, key):
        b = QToolButton(self)
        b.setAccessibleName(name)
        b.setToolTip(f"{name}  ({key})" if key else name)
        b.setCursor(Qt.PointingHandCursor)
        b.setFocusPolicy(Qt.TabFocus)
        if symbol:
            b.setIcon(icon(symbol))
        b.clicked.connect(lambda: action())
        if key:
            QShortcut(key, self, activated=action).setAutoRepeat(False)
        self.controls.append(b)
        return b

    def set_speed(self, speed):
        self.speed = speed
        for value, button in self.speeds.items():
            button.setChecked(value == speed)

    def pause(self):
        self.stepping = False
        self.paused = not self.paused
        name = "Resume" if self.paused else "Pause"
        self.toggle.setAccessibleName(name)
        self.toggle.setToolTip(f"{name}  (Space)")
        self.toggle.setIcon(icon("play" if self.paused else "pause"))
        self.update()

    def step(self):
        if self.decision is not None:
            if self.paused:
                self.pause()
            self.stepping = True

    def toggle_panel(self):
        self.inspect = not self.inspect
        self.update()

    def fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        for b in self.controls:
            b.setVisible(not self.isFullScreen())
        self.setFocus()
        self.update()

    def escape(self):
        if self.isFullScreen():
            self.fullscreen()
        else:
            self.close()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.fullscreen()

    def closeEvent(self, event):
        self.closed = True
        event.accept()

    def save(self):
        target = self.folder / "screenshots"
        try:
            target.mkdir(parents=True, exist_ok=True)
            stem = f"frame-{self.frame:06d}"
            path = target / f"{stem}.png"
            copy = 1
            while path.exists():
                copy += 1
                path = target / f"{stem}-{copy}.png"
            if not self.grab().save(str(path)):
                raise OSError(f"Cannot write {path}")
            message = f"Saved {path.name}"
            print("Screenshot", path, flush=True)
        except OSError as error:
            message = str(error)
        QToolTip.showText(self.mapToGlobal(self.rect().center()), message, self)

    @property
    def scale(self):
        return min(self.width() / 984, self.height() / 592)

    def resizeEvent(self, event):
        s = self.scale
        width, bottom = self.width() / s, self.height() / s - 56

        def place(b, x, w):
            b.setGeometry(round(x * s), round((bottom + 10) * s), round(w * s), round(36 * s))
            size = round(21 * s)
            b.setIconSize(QSize(size, size))
            font = b.font()
            font.setPixelSize(round(15 * s))
            font.setBold(True)
            b.setFont(font)

        place(self.toggle, 16, 45)
        place(self.next, 68, 38)
        for i, b in enumerate(reversed(self.speeds.values())):
            place(b, width - 223 - 54 * i, 51)
        for i, b in enumerate((self.full, self.capture, self.panel)):
            place(b, width - 56 - 46 * i, 41)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#090a0a"))
        if self.isFullScreen():
            game_image(p, QRectF(self.rect()), self.screen_image)
            p.end()
            return
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(self.scale, self.scale)
        width = self.width() / self.scale
        bottom = self.height() / self.scale - 56
        header(p, width, self.name, self.decision.stage if self.decision else 0)
        game_image(
            p, QRectF(0, 56, width - (344 if self.inspect else 0), bottom - 56), self.screen_image
        )
        if self.inspect:
            p.save()
            p.fillRect(QRectF(width - 344, 56, 344, bottom - 56), QColor(PAPER))
            p.translate(width - 344, 56 + (bottom - 536) / 2)
            inspector(p, self.decision, self.frame)
            p.restore()
        p.fillRect(QRectF(0, bottom, width, 56), QColor(INK))
        seconds = self.frame // 60
        clock = f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
        text(p, 126, bottom + 34, clock, 18, "#f9f8f1", MONO, bold=True)
        text(p, 233, bottom + 34, f"Frame {self.frame:,}", 16, "#b6b9b6", MONO)
        p.fillRect(QRectF(width - 162, bottom + 17, 1, 22), QColor("#525554"))
        p.end()


class Viewer:
    """Pace the synchronous emulator and pump Qt events even while playback is paused."""

    def __init__(self, speed, checkpoint, folder, seed=None):
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Playback speed must be finite and positive")
        self.app = QApplication.instance() or QApplication(["Hercules"])
        name = Path(checkpoint).name
        if seed is not None:
            name += f"  ·  seed {seed}"
        self.window = Player(name, folder, speed)
        self.window.show()
        self.window.setFocus()
        self.last_frame = None
        self.paint_at = 0.0
        self.app.processEvents()

    def begin(self, step, stage, frame, move, history):
        views = [picture(view) for view in history]
        views = [views[0]] * (3 - len(views)) + views
        self.window.decision = Decision(step + 1, stage, frame, move, tuple(views))
        self.window.next.setEnabled(True)

    def __call__(self, state, image):
        w = self.window
        now = time.monotonic()
        if self.last_frame is None:
            self.deadline = now
            self.last_frame = state.frame
        speed = w.speed
        self.deadline = max(
            now - 0.10, self.deadline + (state.frame - self.last_frame) / (60 * speed)
        )
        self.last_frame = state.frame
        d = w.decision
        if w.stepping and d and state.frame >= d.start + d.move.frames:
            w.pause()
        w.screen_image = picture(image)
        w.frame = state.frame
        if now >= self.paint_at or w.paused or (d and state.frame == d.start + d.move.frames):
            w.update()
            self.paint_at = now + 1 / 70
        self.app.processEvents()
        while not w.closed and (w.paused or self.deadline - time.monotonic() > 0.02):
            if w.paused or w.speed != speed:
                self.deadline = time.monotonic()
            self.app.processEvents()
            time.sleep(0.010)
        if w.closed:
            raise KeyboardInterrupt
        time.sleep(max(0, self.deadline - time.monotonic()))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.window.close()
        self.app.processEvents()

    def finish(self):
        until = time.monotonic() + 3
        while not self.window.closed and time.monotonic() < until:
            self.app.processEvents()
            time.sleep(0.01)
