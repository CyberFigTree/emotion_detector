"""Face landmark detection using MediaPipe."""

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")
BOX_COLOUR = (0, 255, 0)
POINT_COLOUR = (255, 200, 0)


@dataclass
class Face:
    """One detected face: landmark pixel points and blendshape scores (0 to 1)."""

    points: list[tuple[int, int]]
    blendshapes: dict[str, float]


class FaceDetector:
    """Finds face landmarks in video frames."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._start_time = time.perf_counter()

    def detect(self, frame) -> list[Face]:
        """Return the faces found in the frame."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.perf_counter() - self._start_time) * 1000)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        height, width = frame.shape[:2]
        return [
            Face(
                points=[
                    (int(point.x * width), int(point.y * height))
                    for point in landmarks
                ],
                blendshapes={
                    category.category_name: category.score
                    for category in categories
                },
            )
            for landmarks, categories in zip(
                result.face_landmarks, result.face_blendshapes
            )
        ]

    def close(self) -> None:
        """Free the model's resources."""
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def draw_face(frame, points) -> None:
    """Draw landmark dots and a bounding box on the frame."""
    for x, y in points:
        cv2.circle(frame, (x, y), 1, POINT_COLOUR, -1)
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    cv2.rectangle(frame, (min(xs), min(ys)), (max(xs), max(ys)), BOX_COLOUR, 2)