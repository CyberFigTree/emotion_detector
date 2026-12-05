"""Webcam access helpers."""

import cv2


class Camera:
    """Wraps an OpenCV webcam so it opens and closes cleanly."""

    def __init__(self, index: int = 0) -> None:
        self._capture = cv2.VideoCapture(index)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open camera {index}")

    def read_frame(self):
        """Return the next frame, or None if it could not be read."""
        success, frame = self._capture.read()
        return frame if success else None

    def release(self) -> None:
        """Free the camera so other apps can use it."""
        self._capture.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()