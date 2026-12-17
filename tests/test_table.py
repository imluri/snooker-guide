"""Synthetic calibration scenes. No screen captures required."""

import cv2
import numpy as np
import pytest

from snooker_guide.table import find_table


@pytest.mark.parametrize("cloth", [(46, 102, 42), (156, 93, 25)])
@pytest.mark.parametrize("scale", [0.5, 1, 1.5])
def test_inner_cushions(cloth, scale):
    frame = np.full((540, 960, 3), (37, 48, 66), np.uint8)
    frame[92:448, 100:860] = cloth
    # Raised, felt-colored cushions cast a shadow just inside the table.
    frame[106:434, 140:820] = np.array(cloth) // 2
    frame[110:430, 146:814] = cloth
    for x in (146, 480, 814):
        for y in (110, 430):
            cv2.circle(frame, (x, y), 17, (8, 8, 8), -1)
    cv2.circle(frame, (250, 270), 11, (20, 20, 210), -1)
    cv2.circle(frame, (630, 270), 11, (230, 230, 230), -1)
    cv2.line(frame, (261, 270), (619, 270), (245, 245, 245), 2)
    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    result = find_table(frame)
    assert result is not None
    np.testing.assert_allclose(result, np.array([146, 110, 814, 430]) * scale, atol=1)


@pytest.mark.parametrize("background", [(180, 80, 12), (39, 143, 65)])
def test_flat_felt_in_window(background):
    frame = np.full((400, 800, 3), background, np.uint8)
    frame[24:256, 74:506] = (23, 41, 52)
    frame[40:240, 90:490] = (42, 135, 58)
    assert find_table(frame) == (90, 40, 490, 240)


def test_no_table():
    frame = np.zeros((360, 640, 3), np.uint8)
    assert find_table(frame) is None
    frame[:] = (70, 140, 50)
    assert find_table(frame) is None  # full-screen color wash
    frame[:] = 0
    cv2.rectangle(frame, (48, 44), (588, 314), (70, 140, 50), 12)
    assert find_table(frame) is None  # hollow outline
    frame[:] = 0
    frame[100:250, 250:400] = (40, 120, 36)
    assert find_table(frame) is None  # wrong aspect ratio
    noise = np.random.default_rng(7).integers(0, 256, frame.shape, dtype=np.uint8)
    assert find_table(noise) is None
