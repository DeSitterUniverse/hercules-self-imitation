"""Paint the player from the current screen, recent observations and timed pad input."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF

from .agent.moves import Move
from .sim import DOWN, JUMP, L1, LEFT, PUNCH, R1, RIGHT, START, SWORD, TRIANGLE, UP

PAPER = "#e8e7e1"
INK = "#202223"
MUTED = "#585d5d"
RULE = "#c1c1bb"
ORANGE = "#e64818"
MONO = "Consolas"
SANS = "Segoe UI"
HEAVY = "Arial Black"
BUTTONS = {
    LEFT: "Left",
    RIGHT: "Right",
    UP: "Up",
    DOWN: "Down",
    JUMP: "Jump",
    SWORD: "Sword",
    PUNCH: "Punch",
    TRIANGLE: "Charge",
    START: "Start",
    L1: "L1",
    R1: "R1",
}
MOVES = {
    "jump": "Jump",
    "rise": "Rising strike",
    "fly": "Aerial attack",
    "button": "Button tap",
    "attack": "Sword attack",
    "charge": "Charge",
    "slam": "Slam",
    "strike": "Strike",
    "pulse": "Repeated press",
}


def buttons(mask):
    return " + ".join(name for key, name in BUTTONS.items() if key & mask) or "Released"


def action_name(move):
    if move.key == "move":
        if not move.direction:
            return "Wait"
        if move.direction in (LEFT, RIGHT, UP, DOWN):
            return f"Move {buttons(move.direction).lower()}"
        return buttons(move.direction)
    if move.key == "jump" and move.direction & (LEFT | RIGHT):
        return "Running jump"
    return MOVES.get(move.key, move.key.title())


def picture(array):
    fmt = QImage.Format_RGB888 if array.ndim == 3 else QImage.Format_Grayscale8
    height, width = array.shape[:2]
    return QImage(array.data, width, height, array.strides[0], fmt).copy()


@dataclass
class Decision:
    number: int
    stage: int
    start: int
    move: Move
    views: tuple[QImage, ...]

    def pressed(self, frame):
        """Return the buttons responsible for this frame, including the last held tick."""
        elapsed = frame - self.start
        if elapsed <= 0:
            return 0
        for mask, duration in self.move.inputs():
            elapsed -= duration
            if elapsed <= 0:
                return mask
        return 0


def text(p, x, y, value, size, color=INK, family=SANS, *, bold=False, align="left", italic=False):
    font = QFont(family)
    font.setPixelSize(size)
    font.setBold(bold)
    font.setItalic(italic)
    p.setFont(font)
    p.setPen(QColor(color))
    if align != "left":
        x -= p.fontMetrics().horizontalAdvance(value) / (2 if align == "center" else 1)
    p.drawText(QPointF(x, y), value)


def polygon(p, coords, color):
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in coords]))


def wing(p, x, y):
    """Three cut feathers and a lightning bolt."""
    p.save()
    p.translate(x, y)
    polygon(p, [(0, 0), (24, 0), (20, 5), (4, 5)], ORANGE)
    polygon(p, [(6, 7), (19, 7), (15, 12), (10, 12)], ORANGE)
    polygon(p, [(27, 0), (41, 0), (29, 10), (37, 10), (13, 29), (21, 15), (15, 15)], ORANGE)
    p.restore()


def header(p, width, name, stage):
    p.fillRect(QRectF(0, 0, width, 56), QColor(PAPER))
    p.fillRect(QRectF(0, 55, width, 1), QColor(RULE))
    wing(p, 18, 15)
    text(p, 64, 36, "HERCULES", 22, family=HEAVY, italic=True)
    p.fillRect(221, 17, 1, 22, QColor(RULE))
    font = QFont(MONO)
    font.setPixelSize(16)
    p.setFont(font)
    filename = p.fontMetrics().elidedText(name, Qt.ElideMiddle, int(width - 478))
    text(p, 239, 34, filename, 16, MUTED, MONO)
    label = f"Stage {stage:02}" if stage else "Startup"
    text(p, width - 150, 34, label, 17, bold=True, align="right")
    for i in range(10):
        x = width - 128 + i * 11
        polygon(
            p, [(x, 36), (x + 6, 20), (x + 13, 20), (x + 7, 36)], ORANGE if i < stage else "#c0c1ba"
        )


def pad(p, mask):
    """Display a pad at the instant of the rendered frame. All controls are read-only."""
    p.save()
    p.setPen(QPen(QColor("#f9f8f2"), 1))
    p.setBrush(QColor("#d7d7d0"))
    for x in (80, 262):
        p.drawEllipse(QPointF(x, 206), 60, 60)
    p.translate(80, 206)
    for key in (UP, RIGHT, DOWN, LEFT):
        active = key & mask
        polygon(
            p,
            [(-15, -49), (15, -49), (15, -17), (0, -2), (-15, -17)],
            ORANGE if active else "#303336",
        )
        polygon(p, [(-7, -32), (0, -41), (7, -32)], "#ffffff" if active else "#999d9c")
        p.rotate(90)
    p.restore()
    for x, y, key, color in [
        (262, 171, TRIANGLE, "#77dec0"),
        (298, 206, PUNCH, "#ff8278"),
        (262, 241, JUMP, "#98c9ff"),
        (226, 206, SWORD, "#f8acda"),
    ]:
        p.save()
        p.translate(x, y)
        active = key & mask
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#a9aaa4"))
        p.drawEllipse(QPointF(0, 1), 21, 21)
        p.setPen(QPen(QColor("#b83b19" if active else "#191c1e"), 1))
        p.setBrush(QColor(ORANGE if active else "#303336"))
        p.drawEllipse(QPointF(0, 0), 20, 20)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("white" if active else color), 2.5))
        if key == JUMP:
            p.drawLine(-7, -7, 7, 7)
            p.drawLine(-7, 7, 7, -7)
        elif key == PUNCH:
            p.drawEllipse(QPointF(0, 0), 9, 9)
        elif key == SWORD:
            p.drawRect(QRectF(-8, -8, 16, 16))
        else:
            p.drawPolygon(QPolygonF([QPointF(0, -10), QPointF(-10, 7), QPointF(10, 7)]))
        p.restore()
    for x, key in [(80, L1), (262, R1)]:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#acada6"))
        p.drawRoundedRect(QRectF(x - 31, 118, 62, 23), 5, 5)
        p.setBrush(QColor(ORANGE if mask & key else "#c9cac3"))
        p.drawRoundedRect(QRectF(x - 31, 116, 62, 23), 5, 5)
        text(
            p,
            x,
            132,
            BUTTONS[key],
            14,
            "white" if mask & key else INK,
            MONO,
            bold=True,
            align="center",
        )
    polygon(p, [(158, 199), (185, 206), (158, 213)], ORANGE if mask & START else "#868987")
    text(p, 171, 230, "START", 11, MUTED, MONO, align="center")


def inspector(p: QPainter, decision: Decision | None, frame: int):
    p.fillRect(0, 0, 344, 480, QColor(PAPER))
    mask = 0
    if decision:
        move = decision.move
        mask = decision.pressed(frame)
        elapsed = min(frame - decision.start, move.frames)
        text(p, 22, 31, f"Decision {decision.number:,}", 16, MUTED, bold=True)
        text(p, 322, 31, f"{elapsed}/{move.frames} frames", 15, MUTED, MONO, align="right")
        text(p, 21, 70, action_name(move), 29, bold=True)
        p.fillRect(22, 86, 300, 5, QColor("#c5c6c1"))
        p.fillRect(22, 86, round(300 * elapsed / move.frames), 5, QColor(ORANGE))
    else:
        text(p, 22, 31, "Power on", 16, MUTED, bold=True)
        text(p, 21, 70, "Starting game", 29, bold=True)
    pad(p, mask)
    text(
        p,
        172,
        294,
        buttons(mask) if decision else "Waiting for play",
        17,
        INK,
        MONO,
        bold=True,
        align="center",
    )
    p.fillRect(22, 315, 300, 1, QColor(RULE))
    text(p, 22, 347, "Model input", 16, INK, bold=True)
    text(p, 322, 347, "64 × 48", 16, MUTED, MONO, align="right")
    for i, label in enumerate(("Earlier", "Previous", "Current")):
        x = 22 + i * 102
        rect = QRectF(x, 361, 96, 72)
        if decision:
            p.drawImage(rect, decision.views[i])
        else:
            p.fillRect(rect, QColor("#cdcdc8"))
        text(p, x + 48, 456, label, 14, INK if i == 2 else MUTED, bold=i == 2, align="center")


def game_image(p, bounds, image):
    """Use the active 320×240 area of this core's bordered output, without stretching."""
    src = QRectF(image.rect())
    if (image.width(), image.height()) == (350, 240):
        src = QRectF(18, 0, 320, 240)
    width = min(bounds.width(), bounds.height() * 4 / 3)
    dest = QRectF(0, 0, width, width * 3 / 4)
    dest.moveCenter(bounds.center())
    p.drawImage(dest, image, src)
