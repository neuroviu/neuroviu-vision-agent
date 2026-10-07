import streamlit as st
import cv2
import numpy as np
from pathlib import Path


MODEL_PATH = Path("models/face_detection_yunet.onnx")


def analyze_image(image):
    """
    OpenCV 5 perception function.

    Detects the participant's face and converts the visual result
    into a structured observation, decision, and adaptive action.
    """

    height, width = image.shape[:2]

    detector = cv2.FaceDetectorYN.create(
        str(MODEL_PATH),
        "",
        (width, height),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    )

    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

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

    return {
        "face_box": face_box,
        "confidence": confidence,
        "observation": observation,
        "decision": decision,
        "action": action,
    }


def draw_vision_overlay(image, face_box, observation):
    """
    Draw OpenCV perception information on the image.
    """

    overlay = image.copy()

    height, width = overlay.shape[:2]

    left_boundary = int(width * 0.40)
    right_boundary = int(width * 0.60)

    # Zone boundaries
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

        # Face center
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


def decode_uploaded_image(uploaded_file):
    """
    Convert a Streamlit uploaded image into an OpenCV image.
    """

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8,
    )

    return cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR,
    )


def show_result(image, result, title):
    """
    Display visual perception and agent reasoning.
    """

    overlay_image = draw_vision_overlay(
        image,
        result["face_box"],
        result["observation"],
    )

    display_image = cv2.cvtColor(
        overlay_image,
        cv2.COLOR_BGR2RGB,
    )

    st.subheader(title)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 📷 OpenCV 5 Visual Perception")

        st.image(
            display_image,
            width="stretch",
        )

    with col2:

        st.markdown("#### 🤖 Agent Reasoning")

        if result["confidence"] is not None:

            st.metric(
                "OpenCV 5 Detection Confidence",
                f'{result["confidence"]:.1%}',
            )

        else:

            st.warning("No face detected")

        st.markdown("### 👁️ Observation")
        st.info(result["observation"])

        st.markdown("### 🧠 Agent Decision")
        st.info(result["decision"])

        st.markdown("### ⚡ Adaptive Action")

        if result["decision"] == "CONTINUE":

            st.success(
                f'✓ {result["action"]}'
            )

        else:

            st.warning(
                result["action"]
            )


# ---------------------------------
# PAGE
# ---------------------------------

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
    **OpenCV 5 → Perception → Observation → Agent Decision → Adaptive Action → Re-observation**
    """
)

st.divider()


# ---------------------------------
# FIRST OBSERVATION
# ---------------------------------

uploaded_file = st.file_uploader(
    "Step 1 — Upload the initial visual observation",
    type=["jpg", "jpeg", "png"],
    key="initial_observation",
)


if uploaded_file is not None:

    image = decode_uploaded_image(uploaded_file)

    if image is None:

        st.error("Unable to read this image.")
        st.stop()

    first_result = analyze_image(image)

    show_result(
        image,
        first_result,
        "🔎 Observation 1",
    )

    st.divider()

    # ---------------------------------
    # AGENT TRACE
    # ---------------------------------

    st.subheader("🔄 Agent Loop")

    st.write(
        f'**1. Observe:** OpenCV 5 detected '
        f'**{first_result["observation"]}**'
    )

    st.write(
        f'**2. Decide:** Agent selected '
        f'**{first_result["decision"]}**'
    )

    st.write(
        f'**3. Act:** {first_result["action"]}'
    )

    # ---------------------------------
    # RE-OBSERVATION
    # ---------------------------------

    if first_result["decision"] == "REPOSITION":

        st.info(
            "The visual evidence requires another observation. "
            "Follow the requested action, then provide a new image."
        )

        second_file = st.file_uploader(
            "Step 2 — Upload the follow-up observation",
            type=["jpg", "jpeg", "png"],
            key="followup_observation",
        )

        if second_file is None:

            st.write(
                "**4. Re-observe:** Waiting for new visual evidence..."
            )

        else:

            second_image = decode_uploaded_image(second_file)

            if second_image is None:

                st.error(
                    "Unable to read the follow-up image."
                )

            else:

                second_result = analyze_image(
                    second_image
                )

                st.divider()

                show_result(
                    second_image,
                    second_result,
                    "🔎 Observation 2",
                )

                st.divider()

                st.subheader(
                    "🧠 Agent Trace"
                )

                st.write(
                    f'**Observation 1:** '
                    f'{first_result["observation"]}'
                )

                st.write(
                    f'**Decision 1:** '
                    f'{first_result["decision"]}'
                )

                st.write(
                    f'**Action 1:** '
                    f'{first_result["action"]}'
                )

                st.write("⬇️")

                st.write(
                    f'**Observation 2:** '
                    f'{second_result["observation"]}'
                )

                st.write(
                    f'**Decision 2:** '
                    f'{second_result["decision"]}'
                )

                st.write(
                    f'**Action 2:** '
                    f'{second_result["action"]}'
                )

                if second_result["decision"] == "CONTINUE":

                    st.success(
                        "✅ Agent loop completed: "
                        "the new visual evidence satisfied "
                        "the requested correction."
                    )

                else:

                    st.warning(
                        "🔄 Additional correction is required. "
                        "The agent would request another observation."
                    )

    else:

        st.success(
            "✅ Initial visual evidence satisfies the agent's "
            "position requirement. The agent can continue."
        )

        st.write(
            "**4. Continue:** No corrective re-observation required."
        )


st.divider()

st.caption(
    "NeuroViu Vision Agent • Research prototype • "
    "Visual observations guide agent actions • "
    "Not a diagnostic system"
)
