import streamlit as st
import cv2
import numpy as np
from pathlib import Path


MODEL_PATH = Path("models/face_detection_yunet.onnx")


def draw_vision_overlay(image, face_box, observation):
    """
    Draw the OpenCV perception overlay:
    - LEFT / CENTER / RIGHT zones
    - detected face bounding box
    - face center point
    - current observation
    """

    overlay = image.copy()
    height, width = overlay.shape[:2]

    left_boundary = int(width * 0.40)
    right_boundary = int(width * 0.60)

    # Draw zone boundaries
    cv2.line(
        overlay,
        (left_boundary, 0),
        (left_boundary, height),
        (255, 255, 255),
        2,
    )

    cv2.line(
        overlay,
        (right_boundary, 0),
        (right_boundary, height),
        (255, 255, 255),
        2,
    )

    # Zone labels
    cv2.putText(
        overlay,
        "LEFT",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        overlay,
        "CENTER",
        (left_boundary + 20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        overlay,
        "RIGHT",
        (right_boundary + 20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    if face_box is not None:
        x, y, face_width, face_height = [
            int(value) for value in face_box
        ]

        # Face bounding box
        cv2.rectangle(
            overlay,
            (x, y),
            (x + face_width, y + face_height),
            (0, 255, 0),
            3,
        )

        # Face center point
        center_x = int(x + face_width / 2)
        center_y = int(y + face_height / 2)

        cv2.circle(
            overlay,
            (center_x, center_y),
            8,
            (0, 0, 255),
            -1,
        )

        # Observation label
        cv2.putText(
            overlay,
            f"DETECTED: {observation}",
            (20, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    return overlay


st.set_page_config(
    page_title="NeuroViu Vision Agent",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 NeuroViu Vision Agent")

st.caption(
    "Agentic vision that sees, reasons, and adapts "
    "to human behavior in real time."
)

st.markdown(
    """
    **OpenCV 5 → Perception → Observation → Agent Decision → Adaptive Action**
    """
)

uploaded_file = st.file_uploader(
    "Upload an image for the vision agent",
    type=["jpg", "jpeg", "png"],
)


if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8,
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR,
    )

    if image is None:
        st.error("Unable to read this image.")
        st.stop()

    height, width = image.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        str(MODEL_PATH),
        "",
        (width, height),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    )

    detector.setInputSize(
        (width, height)
    )

    _, faces = detector.detect(image)

    # ---------------------------------
    # PERCEPTION → DECISION → ACTION
    # ---------------------------------

    face_box = None
    confidence = None

    if faces is None or len(faces) == 0:

        observation = "NOT DETECTED"
        decision = "REPOSITION"
        action = "Move into the camera view"

    else:

        face = faces[0]

        x, y, face_width, face_height = face[:4]

        face_box = (
            x,
            y,
            face_width,
            face_height,
        )

        confidence = float(face[-1])

        subject_x = x + (face_width / 2)

        left_boundary = width * 0.40
        right_boundary = width * 0.60

        if subject_x < left_boundary:

            observation = "LEFT"
            decision = "REPOSITION"
            action = "Move right"

        elif subject_x > right_boundary:

            observation = "RIGHT"
            decision = "REPOSITION"
            action = "Move left"

        else:

            observation = "CENTER"
            decision = "CONTINUE"
            action = "Position confirmed"

    # ---------------------------------
    # CREATE VISUAL EXPLANATION
    # ---------------------------------

    overlay_image = draw_vision_overlay(
        image,
        face_box,
        observation,
    )

    display_image = cv2.cvtColor(
        overlay_image,
        cv2.COLOR_BGR2RGB,
    )

    # ---------------------------------
    # USER INTERFACE
    # ---------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📷 OpenCV 5 Visual Perception")

        st.image(
            display_image,
            use_container_width=True,
        )

        st.caption(
            "OpenCV 5 perception zones and detected subject position."
        )

    with col2:

        st.subheader("🤖 Agent Reasoning")

        if confidence is not None:

            st.metric(
                "OpenCV 5 Detection Confidence",
                f"{confidence:.1%}",
            )

        else:

            st.warning("No face detected")

        st.divider()

        st.markdown("### 👁️ Observation")
        st.info(observation)

        st.markdown("### 🧠 Agent Decision")
        st.info(decision)

        st.markdown("### ⚡ Adaptive Action")

        if decision == "CONTINUE":

            st.success(
                f"✓ {action}"
            )

        else:

            st.warning(action)

        st.divider()

        st.caption(
            "Visual evidence directly changes the agent's next action."
        )


st.divider()

st.caption(
    "NeuroViu Vision Agent • Research prototype • Not a diagnostic system"
)