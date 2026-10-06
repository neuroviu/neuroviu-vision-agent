"""
NeuroViu Vision Agent
OpenCV AI Competition 2026

OpenCV 5 perception -> observation -> decision -> action loop.
"""

from pathlib import Path
import sys
import cv2


IMAGE_PATH = Path(
    sys.argv[1] if len(sys.argv) > 1 else "test_images/participant.jpg"
)
MODEL_PATH = Path("models/face_detection_yunet.onnx")


def analyze_position(subject_x: float, frame_width: int) -> dict:
    """Convert visual position into an agent decision."""

    left_boundary = frame_width * 0.40
    right_boundary = frame_width * 0.60

    if subject_x < left_boundary:
        return {
            "observation": "LEFT",
            "decision": "REPOSITION",
            "action": "Move right",
        }

    if subject_x > right_boundary:
        return {
            "observation": "RIGHT",
            "decision": "REPOSITION",
            "action": "Move left",
        }

    return {
        "observation": "CENTER",
        "decision": "CONTINUE",
        "action": "Position confirmed",
    }


def main():
    print("=" * 55)
    print("NeuroViu Vision Agent")
    print("OpenCV 5 Perception Loop")
    print("=" * 55)

    print(f"OpenCV version: {cv2.__version__}")

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        raise FileNotFoundError(f"Could not load {IMAGE_PATH}")

    frame_height, frame_width = image.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        str(MODEL_PATH),
        "",
        (frame_width, frame_height),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    )

    _, faces = detector.detect(image)

    print("\nPERCEPTION")

    if faces is None or len(faces) == 0:
        print("No face detected")

        print("\nOBSERVATION")
        print("NOT DETECTED")

        print("\nAGENT DECISION")
        print("REPOSITION")

        print("\nACTION")
        print("Move into camera view")
        return

    # Use the highest-confidence detected face.
    face = max(faces, key=lambda detected_face: detected_face[-1])

    x, y, width, height = face[:4]
    confidence = float(face[-1])

    subject_center_x = x + (width / 2)

    result = analyze_position(subject_center_x, frame_width)

    print("Face detected")
    print(f"Frame size: {frame_width} x {frame_height}")
    print(f"Face center x: {subject_center_x:.1f}")
    print(f"Detection confidence: {confidence:.3f}")

    print("\nOBSERVATION")
    print(result["observation"])

    print("\nAGENT DECISION")
    print(result["decision"])

    print("\nACTION")
    print(result["action"])


if __name__ == "__main__":
    main()