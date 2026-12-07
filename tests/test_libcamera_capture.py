"""The libcamera backend's size and format arithmetic, without a camera."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")

from glanced import paths  # noqa: E402
from glanced.libcamera_capture import (  # noqa: E402
    LibcameraCapture,
    _capture_size,
    _configured_rotation,
)


class _FakeLib:
    class properties:
        Rotation = "Rotation"


class _FakeCamera:
    def __init__(self, rotation):
        self.properties = {"Rotation": rotation}


def test_the_size_floor_clears_the_software_isp_abort():
    # Below half the sensor width libcamera picks the binned mode and the
    # SoftwareIsp asserts on an out-of-range histogram bin; 1280x720 is such
    # a request.
    assert _capture_size((3856, 2176), 1280, 720) == (1944, 1094)


def test_a_size_above_the_floor_is_kept():
    # 1944x1094 is what a 1280x720 request is widened to (and what libcamera
    # then negotiates down to 1940x1090).
    assert _capture_size((3856, 2176), 1944, 1094) == (1944, 1094)


def test_no_size_means_the_native_mode():
    assert _capture_size((3856, 2176), 0, 0) == (3856, 2176)


def test_an_oversized_request_is_clamped_to_the_sensor():
    assert _capture_size((3856, 2176), 4000, 3000) == (3856, 2176)


def test_odd_sizes_are_rounded_down():
    assert _capture_size((3856, 2176), 1951, 1091) == (1950, 1090)


def _capture(fmt, width, height, stride):
    capture = LibcameraCapture()
    capture._size = (width, height)
    capture._stride = stride
    capture._format = fmt
    return capture


def test_xrgb8888_is_bgrx_in_memory_with_a_padded_stride():
    # Two pixels over a 12-byte row: 8 used, 4 of stride padding.
    raw = np.array(
        [
            10, 20, 30, 0, 11, 21, 31, 0, 99, 99, 99, 99,
            40, 50, 60, 0, 41, 51, 61, 0, 99, 99, 99, 99,
        ],
        dtype=np.uint8,
    )
    image = _capture("XRGB8888", 2, 2, 12)._to_bgr(raw)
    assert image.shape == (2, 2, 3)
    assert image.tolist() == [
        [[10, 20, 30], [11, 21, 31]],
        [[40, 50, 60], [41, 51, 61]],
    ]


def test_rgb888_is_reversed_into_bgr():
    raw = np.array(
        [
            1, 2, 3, 4, 5, 6, 0, 0,
            7, 8, 9, 10, 11, 12, 0, 0,
        ],
        dtype=np.uint8,
    )
    image = _capture("RGB888", 2, 2, 8)._to_bgr(raw)
    assert image.tolist() == [
        [[3, 2, 1], [6, 5, 4]],
        [[9, 8, 7], [12, 11, 10]],
    ]


def test_a_short_buffer_is_an_error():
    raw = np.zeros(6, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="short"):
        _capture("RGB888", 2, 2, 8)._to_bgr(raw)


def test_rotation_180_turns_the_picture_round():
    image = np.arange(4 * 2 * 3, dtype=np.uint8).reshape(2, 4, 3)
    capture = _capture("BGR888", 4, 2, 12)
    capture._rotation = 180
    assert np.array_equal(capture._rotate(image), image[::-1, ::-1])


def test_rotation_90_swaps_the_sides():
    image = np.zeros((2, 4, 3), dtype=np.uint8)
    capture = _capture("BGR888", 4, 2, 12)
    capture._rotation = 90
    assert capture._rotate(image).shape == (4, 2, 3)


def test_the_frame_is_scaled_to_the_requested_size():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    assert LibcameraCapture(width=100, height=50)._scale(image).shape == (50, 100, 3)


def test_the_request_is_never_upscaled():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    assert LibcameraCapture(width=200, height=100)._scale(image) is image


def test_a_sideways_sensor_scales_before_turning():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    capture = LibcameraCapture(width=100, height=50)
    capture._rotation = 90
    # The delivered frame comes out 100x50, so the pre-turn scale is 50x100.
    assert capture._scale(image).shape == (100, 50, 3)


def test_glance_rotate_is_read_first(tmp_path, monkeypatch):
    monkeypatch.setenv("GLANCE_ROTATE", "90")
    monkeypatch.setattr(paths, "ROTATION_FILE", tmp_path / "missing")
    assert _configured_rotation(_FakeLib, _FakeCamera(180)) == 90


def test_the_rotation_file_is_the_second_choice(tmp_path, monkeypatch):
    monkeypatch.delenv("GLANCE_ROTATE", raising=False)
    target = tmp_path / "camera-rotation"
    target.write_text("180\n")
    monkeypatch.setattr(paths, "ROTATION_FILE", target)
    assert _configured_rotation(_FakeLib, _FakeCamera(0)) == 180


def test_an_invalid_rotation_falls_back_to_the_camera_property(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.delenv("GLANCE_ROTATE", raising=False)
    target = tmp_path / "camera-rotation"
    target.write_text("45\n")
    monkeypatch.setattr(paths, "ROTATION_FILE", target)
    assert _configured_rotation(_FakeLib, _FakeCamera(270)) == 270
    assert "ignoring rotation" in caplog.text
