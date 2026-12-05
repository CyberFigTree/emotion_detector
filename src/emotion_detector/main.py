"""Entry point for the emotion detector."""

from emotion_detector.face_detection import FaceDetector, draw_face
import logging
import time

import cv2

from emotion_detector.camera import Camera

WINDOW_NAME = "Emotion Detector"
QUIT_KEY = ord("q")
LOG_INTERVAL_SECONDS = 1.0
TOP_BLENDSHAPES_TO_LOG = 5

logger = logging.getLogger(__name__)


def format_top_blendshapes(blendshapes: dict[str, float], count: int) -> str:
    """Return the strongest blendshape scores as text, e.g. 'jawOpen 0.62, ...'."""
    strongest = sorted(blendshapes.items(), key=lambda item: item[1], reverse=True)
    return ", ".join(f"{name} {score:.2f}" for name, score in strongest[:count])


def main() -> None:
    """Show the webcam feed until the user presses Q."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("emotion_detector.log"),
        ],
    )
    logger.info("Starting camera")

    frame_count = 0
    last_log_time = time.perf_counter()

    with Camera() as camera, FaceDetector() as detector:
        while True:
            frame = camera.read_frame()
            if frame is None:
                logger.warning("No frame received, stopping")
                break

            frame = cv2.flip(frame, 1)
            faces = detector.detect(frame)
            for face in faces:
                draw_face(frame, face.points)
            cv2.imshow(WINDOW_NAME, frame)
            frame_count += 1

            now = time.perf_counter()
            elapsed = now - last_log_time
            if elapsed >= LOG_INTERVAL_SECONDS:
                height, width = frame.shape[:2]
                logger.info(
                    "FPS: %.1f | Frame size: %dx%d",
                    frame_count / elapsed, width, height,
                )
                if faces:
                    logger.info(
                        "Top blendshapes: %s",
                        format_top_blendshapes(
                            faces[0].blendshapes, TOP_BLENDSHAPES_TO_LOG
                        ),
                    )
                else:
                    logger.info("No face detected")
                frame_count = 0
                last_log_time = now

            if cv2.waitKey(1) & 0xFF == QUIT_KEY:
                logger.info("Q pressed, quitting")
                break

    cv2.destroyAllWindows()
    logger.info("Camera released, app closed")


if __name__ == "__main__":
    main()