"""Playback and capture checks that don't need the game files or a display server."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QTest

from hercules.agent.moves import JUMP, LEFT, RIGHT, SWORD, Move
from hercules.panel import Decision, buttons, game_image, picture
from hercules.play import Viewer


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    with Viewer(2, "campaign.pt", tmp_path) as v:
        v.window.activateWindow()
        v.app.processEvents()
        yield v


def test_active_buttons_follow_each_press_and_release():
    move = Move("fly", RIGHT, 4, 2)
    d = Decision(1, 1, 100, move, ())
    assert d.pressed(100) == 0
    assert buttons(d.pressed(102)) == "Right + Jump"
    assert d.pressed(103) == d.pressed(106) == RIGHT | SWORD
    assert d.pressed(107) == d.pressed(100 + move.frames) == RIGHT
    assert d.pressed(101 + move.frames) == 0
    assert buttons(LEFT | JUMP) == "Left + Jump"
    assert buttons(0) == "Released"


def test_aspect_ratio_and_borders_leave_source_pixels_intact():
    source = np.zeros((240, 350, 3), dtype=np.uint8)
    source[:, 18:338, 0] = 255
    original = source.copy()
    target = QImage(400, 240, QImage.Format_RGB32)
    target.fill(Qt.black)
    with QPainter(target) as painter:
        game_image(painter, QRectF(target.rect()), picture(source))
    assert target.pixelColor(39, 90).red() == target.pixelColor(360, 90).red() == 0
    assert target.pixelColor(40, 90).red() == target.pixelColor(359, 90).red() == 255
    assert np.array_equal(source, original)


def test_input_strip_pads_with_oldest_view_and_copies_the_data(viewer):
    first = np.full((48, 64), 100, np.uint8)
    second = np.full_like(first, 200)
    viewer.begin(1, 2, 688, Move("jump", RIGHT, 38), [first, second])
    first.fill(0)
    decision = viewer.window.decision
    assert (decision.stage, decision.number) == (2, 2)
    assert [im.pixelColor(0, 0).red() for im in decision.views] == [100, 100, 200]


def test_player_keyboard_and_screenshots(viewer, tmp_path):
    w = viewer.window
    QTest.keyClick(w, Qt.Key_Space)
    assert w.paused
    QTest.keyClick(w, Qt.Key_4)
    assert w.speed == 4 and w.speeds[4].isChecked()
    QTest.keyClick(w, Qt.Key_I)
    assert not w.inspect
    QTest.keyClick(w, Qt.Key_F)
    assert w.isFullScreen() and not w.toggle.isVisible()
    QTest.keyClick(w, Qt.Key_Escape)
    assert not w.isFullScreen() and w.toggle.isVisible()
    QTest.keyClick(w, Qt.Key_S)
    QTest.keyClick(w, Qt.Key_S)
    shots = list((tmp_path / "screenshots").glob("*.png"))
    assert len(shots) == 2 and all(not QImage(str(path)).isNull() for path in shots)
    assert not list(tmp_path.glob("event-*.png"))
    QTest.keyClick(w, Qt.Key_Q)
    assert w.closed


def test_step_pauses_at_the_end_of_the_decision(viewer):
    w = viewer.window
    image = np.zeros((240, 350, 3), np.uint8)
    viewer.begin(0, 1, 100, Move("move", LEFT, 4), [image[:48, :64, 0].copy()])
    w.pause()
    QTest.keyClick(w, Qt.Key_Right)
    assert w.stepping and not w.paused
    viewer(SimpleNamespace(frame=102), image)
    assert w.stepping and not w.paused
    observed = []

    def resume():
        observed.append((w.paused, w.stepping, w.frame))
        if w.paused:
            w.pause()

    QTimer.singleShot(0, resume)
    viewer(SimpleNamespace(frame=104), image)
    assert observed == [(True, False, 104)]


@pytest.mark.parametrize("speed", [0, -1, float("nan"), float("inf")])
def test_invalid_speed_is_rejected_before_window_creation(tmp_path, speed):
    with pytest.raises(ValueError, match="speed"):
        Viewer(speed, "campaign.pt", tmp_path)
