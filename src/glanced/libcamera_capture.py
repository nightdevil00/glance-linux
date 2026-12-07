"""libcamera capture, for cameras the kernel's V4L2 nodes cannot feed.

The MIPI cameras behind Intel's IPU6/IPU7 (and the Apple ISP on Asahi) only
expose raw Bayer nodes under /dev/video*. The ISP that turns those into
pictures lives in libcamera's software path (Simple pipeline + SoftwareIsp),
not in the kernel driver. OpenCV's V4L2 backend opens such a node and then
never gets a frame, which is why enrollment used to stop with no captures.

This module gives `camera.Camera` the same grab/retrieve/release interface it
uses for `cv2.VideoCapture`, backed by libcamera's Python bindings.

One sharp edge: the SoftwareIsp in libcamera 0.7.x has a statistics bug on
these sensors. Asking for a size below half the sensor width makes it pick
the binned sensor mode and then abort the whole process on an out-of-range
histogram bin. `_capture_size` therefore keeps the request above that
threshold, and `retrieve` scales the result back down to the size the caller
asked for — attention still gets its 640-wide frames without resizing them
itself.
"""

from __future__ import annotations

import logging
import mmap
import os
import select
import time
from typing import Optional, Sequence

import numpy as np

from . import paths

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

log = logging.getLogger("glanced.libcamera_capture")

#: How long `grab()` waits for the next completed request before deciding
#: the camera has stopped delivering. Matches camera.STALL_TIMEOUT.
STALL_TIMEOUT = 5.0


def _configured_rotation(lib, camera) -> int:
    """Degrees to turn a libcamera frame clockwise (0/90/180/270).

    `$GLANCE_ROTATE` wins, then `paths.ROTATION_FILE`, then the camera's own
    Rotation property. Some MIPI sensors are mounted upside down without the
    kernel driver declaring it (libcamera then reports Rotation = 0), so the
    last word has to be a setting the user can write.
    """
    raw = os.environ.get("GLANCE_ROTATE", "").strip()
    if not raw:
        try:
            raw = paths.ROTATION_FILE.read_text().strip()
        except OSError:
            raw = ""
    if raw:
        try:
            rotation = int(raw) % 360
        except ValueError:
            rotation = -1
        if rotation in (0, 90, 180, 270):
            return rotation
        log.warning("ignoring rotation %r (expected 0, 90, 180 or 270)", raw)
    try:
        return int(camera.properties.get(lib.properties.Rotation) or 0) % 360
    except Exception:
        return 0


def _libcamera():
    import libcamera

    return libcamera


def cameras() -> list[str]:
    """Ids of the cameras libcamera can operate, [] if it is unavailable."""
    try:
        lib = _libcamera()
    except ImportError:
        return []
    try:
        return [camera.id for camera in lib.CameraManager.singleton().cameras]
    except Exception:
        return []


def available() -> bool:
    return bool(cameras())


def _pick_camera(lib, manager, device: str):
    found = list(manager.cameras)
    if not found:
        raise RuntimeError("libcamera reports no cameras")
    selector = device.split(":", 1)[1] if ":" in device else ""
    if not selector:
        return found[0]
    if selector.isdigit():
        index = int(selector)
        if index >= len(found):
            raise RuntimeError(f"libcamera has no camera {index} (found {len(found)})")
        return found[index]
    for camera in found:
        if camera.id == selector:
            return camera
    raise RuntimeError(f"libcamera has no camera {selector!r}")


def _capture_size(native: Sequence[int], width: int, height: int) -> tuple[int, int]:
    """A size libcamera can stream without tripping the SoftwareIsp abort.

    Requests at or above half the sensor width force the full (unbinned)
    sensor mode. `+ 16` keeps us clear of the exact boundary, which the
    pipeline rounds back down to the binned size.
    """
    native_w, native_h = int(native[0]), int(native[1])
    w, h = int(width or 0), int(height or 0)
    if w <= 0 or h <= 0:
        w, h = native_w, native_h
    floor = native_w // 2 + 16
    if w < floor:
        h = max(1, round(h * floor / w))
        w = floor
    if w >= native_w:
        return (native_w & ~1, native_h & ~1)
    return (max(2, w & ~1), max(2, h & ~1))


class LibcameraCapture:
    """The slice of `cv2.VideoCapture` that `camera.Camera` uses."""

    def __init__(
        self,
        device: str = "libcamera",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        rotation: Optional[int] = None,
    ) -> None:
        self.device = device
        self._width = width
        self._height = height
        self._fps = fps
        self._rotation_override = rotation
        self._rotation = 0
        self._libcamera = None
        self._manager = None
        self._camera = None
        self._stream = None
        self._allocator = None
        self._buffers = []
        self._requests = []
        self._pending = None
        self._size = (0, 0)
        self._stride = 0
        self._format = ""
        self._opened = False
        self._acquired = False
        self._closing = False

    # -- cv2.VideoCapture surface -------------------------------------

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV spelling
        return self._opened

    def set(self, prop, value) -> bool:  # noqa: N802 - OpenCV spelling
        # The size is chosen in open() from the sensor's native mode; the
        # other properties are hints a V4L2 driver would take and libcamera
        # negotiates itself.
        return True

    def grab(self) -> bool:
        if not self._opened or self._closing:
            return False
        self._requeue_pending()
        deadline = time.monotonic() + STALL_TIMEOUT
        while not self._closing:
            ready = self._manager.get_ready_requests()
            if ready:
                picked = None
                for request in ready:
                    if (
                        picked is None
                        and not self._closing
                        and request.status == self._libcamera.Request.Status.Complete
                    ):
                        picked = request
                    else:
                        self._requeue(request)
                if picked is not None:
                    self._pending = picked
                    return True
                deadline = time.monotonic() + STALL_TIMEOUT
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                select.select([self._manager.event_fd], [], [], min(0.02, remaining))
            except (OSError, ValueError):
                time.sleep(min(0.02, remaining))
        return False

    def retrieve(self) -> tuple[bool, Optional[np.ndarray]]:
        if self._pending is None:
            return False, None
        request, self._pending = self._pending, None
        try:
            frame = request.buffers[self._stream]
            plane = frame.planes[0]
            view, mapping = self._map_plane(plane)
            try:
                image = self._to_bgr(view)
                image = self._scale(image)
                if self._rotation:
                    image = self._rotate(image)
            finally:
                del view
                mapping.close()
        finally:
            self._requeue(request)
        return True, image

    def release(self) -> None:
        self._closing = True
        self._pending = None
        camera = self._camera
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
            if self._acquired:
                try:
                    camera.release()
                except Exception:
                    pass
        self._acquired = False
        self._opened = False
        self._camera = None
        self._stream = None
        self._requests = []
        self._buffers = []
        self._allocator = None

    # -- libcamera plumbing -------------------------------------------

    def open(self) -> "LibcameraCapture":
        if self._opened:
            return self
        lib = _libcamera()
        self._libcamera = lib
        manager = lib.CameraManager.singleton()
        self._manager = manager
        camera = _pick_camera(lib, manager, self.device)
        self._camera = camera
        camera.acquire()
        self._acquired = True
        self._rotation = (
            self._rotation_override
            if self._rotation_override is not None
            else _configured_rotation(lib, camera)
        )
        try:
            config = camera.generate_configuration([lib.StreamRole.Viewfinder])
            stream_config = config.at(0)
            native = (stream_config.size.width, stream_config.size.height)
            width, height = _capture_size(native, self._width, self._height)
            stream_config.size = lib.Size(width, height)
            stream_config.pixel_format = lib.formats.RGB888
            status = config.validate()
            if status == lib.CameraConfiguration.Status.Invalid:
                raise RuntimeError("libcamera rejected the capture configuration")
            stream_config = config.at(0)
            camera.configure(config)

            self._stream = stream_config.stream
            self._size = (stream_config.size.width, stream_config.size.height)
            self._stride = stream_config.stride
            self._format = str(stream_config.pixel_format)

            self._allocator = lib.FrameBufferAllocator(camera)
            self._allocator.allocate(self._stream)
            self._buffers = self._allocator.buffers(self._stream)
            self._requests = []
            for buffer in self._buffers:
                request = camera.create_request()
                request.add_buffer(self._stream, buffer)
                self._requests.append(request)

            camera.start()
            for request in self._requests:
                camera.queue_request(request)
            self._opened = True
            return self
        except Exception:
            if self._acquired:
                camera.release()
                self._acquired = False
            raise

    def _requeue(self, request) -> None:
        try:
            request.reuse()
            self._camera.queue_request(request)
        except Exception:
            # The camera is stopping, or the request was cancelled. Nothing
            # left to give back; the next start rebuilds its own requests.
            pass

    def _requeue_pending(self) -> None:
        if self._pending is not None:
            request, self._pending = self._pending, None
            self._requeue(request)

    def _map_plane(self, plane):
        """Map a FrameBuffer plane, returning (view, mmap object)."""
        if plane.offset % mmap.ALLOCATIONGRANULARITY == 0:
            mapping = mmap.mmap(plane.fd, plane.length, offset=plane.offset)
            view = np.frombuffer(mapping, dtype=np.uint8)
        else:  # offsets are page-aligned in practice; keep a safe path
            mapping = mmap.mmap(plane.fd, plane.offset + plane.length)
            whole = np.frombuffer(mapping, dtype=np.uint8)
            view = whole[plane.offset : plane.offset + plane.length]
        return view, mapping

    def _scale(self, image: np.ndarray) -> np.ndarray:
        """Deliver the size the caller asked for, within reason.

        The stream has to stay above half the sensor width (see the module
        docstring), but nothing downstream wants 1940x1090: attention asks
        for 640 so it can skip a resize, and enrollment's glare crop was
        designed around a 1280-wide frame. Never upscale.
        """
        if cv2 is None:
            return image
        width, height = self._width, self._height
        if width <= 0 or height <= 0:
            return image
        if self._rotation in (90, 270):
            # Scaling happens in sensor orientation, before the turn.
            width, height = height, width
        native_width, native_height = image.shape[1], image.shape[0]
        if width >= native_width or height >= native_height:
            return image
        return cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_AREA)

    def _rotate(self, image: np.ndarray) -> np.ndarray:
        if cv2 is None:
            return image
        if self._rotation == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if self._rotation == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        if self._rotation == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return image

    def _to_bgr(self, raw: np.ndarray) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("opencv-python is required for capture")
        width, height = self._size
        stride = self._stride or width
        fmt = self._format.upper()
        available = len(raw)

        def rows(row_bytes: int) -> np.ndarray:
            need = stride * height
            if available < need:
                raise RuntimeError(
                    f"short {fmt} buffer: {available} < {need} bytes"
                )
            packed = raw[:need].reshape(height, stride)
            return packed[:, : row_bytes * width].reshape(height, width, row_bytes)

        if fmt in ("XRGB8888", "ARGB8888", "BGRX", "BGRA"):
            # libcamera names are word order; little-endian memory is BGRX.
            return np.ascontiguousarray(rows(4)[:, :, :3])
        if fmt in ("XBGR8888", "ABGR8888", "RGBX", "RGBA"):
            return np.ascontiguousarray(rows(4)[:, :, 2::-1])
        if fmt in ("RGB888", "RGB24"):
            return np.ascontiguousarray(rows(3)[:, :, ::-1])
        if fmt in ("BGR888", "BGR24"):
            return np.ascontiguousarray(rows(3))
        if fmt in ("YUYV", "YUY2"):
            return cv2.cvtColor(rows(2), cv2.COLOR_YUV2BGR_YUYV)
        if fmt == "UYVY":
            return cv2.cvtColor(rows(2), cv2.COLOR_YUV2BGR_UYVY)
        if fmt == "MJPEG":
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError("could not decode a libcamera MJPEG frame")
            return image
        if fmt == "NV12":
            y_row = stride
            uv_row = stride
            need = y_row * height + uv_row * (height // 2)
            if available < need:
                raise RuntimeError(f"short NV12 buffer: {available} < {need} bytes")
            y = raw[: y_row * height].reshape(height, y_row)[:, :width]
            uv = raw[y_row * height : need].reshape(height // 2, uv_row)[:, :width]
            packed = np.empty((height + height // 2, width), dtype=np.uint8)
            packed[:height] = y
            packed[height:] = uv
            return cv2.cvtColor(packed, cv2.COLOR_YUV2BGR_NV12)
        raise RuntimeError(f"libcamera delivered unsupported format {self._format}")
