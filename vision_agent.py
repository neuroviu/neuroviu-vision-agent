"""
NeuroViu Vision Agent
OpenCV AI Competition 2026

OpenCV 5 perception -> observation -> decision -> action loop.
"""

from pathlib import Path
import sys
import cv2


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


def analyze_image(image_path) -> dict:
    """
    Analyze an image using OpenCV 5 and YuNet.

    Returns structured perception and agent decision results.
    """

    image_path = Path(image_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load {image_path}"
        )

    frame_height, frame_width = image.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        str(MODEL_PATH),
        "",
        (frame_width, frame_height),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    )

    detector.setInputSize(
        (frame_width, frame_height)
    )

    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        return {
            "observation": "NOT DETECTED",
            "decision": "REPOSITION",
            "action": "Move into camera view",
            "confidence": None,
        }

    # Use highest-confidence detected face.
    face = max(
        faces,
        key=lambda detected_face: detected_face[-1],
    )

    x, y, width, height = face[:4]
    confidence = float(face[-1])

    subject_center_x = x + (width / 2)

    result = analyze_position(
        subject_center_x,
        frame_width,
    )

    result["confidence"] = confidence

    return result


def main():
    """
    Command-line demonstration.
    """

    image_path = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "test_images/participant.jpg"
    )

    print("=" * 55)
    print("NeuroViu Vision Agent")
    print("OpenCV 5 Perception Loop")
    print("=" * 55)

    print(f"OpenCV version: {cv2.__version__}")
    print(f"Image: {image_path}")

    result = analyze_image(image_path)

    print("\nOBSERVATION")
    print(result["observation"])

    print("\nAGENT DECISION")
    print(result["decision"])

    print("\nACTION")
    print(result["action"])

    print("\nCONFIDENCE")

    if result["confidence"] is None:
        print("N/A")
    else:
        print(f'{result["confidence"]:.3f}')


if __name__ == "__main__":
    main()