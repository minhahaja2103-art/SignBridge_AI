
print("CHECK 1: Starting imports", flush=True)

import base64
import html
import json
import os
import tempfile
from pathlib import Path

print("CHECK 2: Basic imports OK", flush=True)

import cv2
print("CHECK 3: OpenCV OK", flush=True)

import numpy as np
print("CHECK 4: NumPy OK", flush=True)

import pandas as pd
print("CHECK 5: Pandas OK", flush=True)

import streamlit as st
print("CHECK 6: Streamlit OK", flush=True)

import tensorflow as tf
print("CHECK 7: TensorFlow OK", flush=True)

import mediapipe as mp
print("CHECK 8: MediaPipe OK", flush=True)

from PIL import Image
print("CHECK 9: PIL OK", flush=True)

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
print("CHECK 10: MediaPipe Tasks OK", flush=True)

from modules.word_recognition import predict_word, word_classes
print("CHECK 11: Word recognition OK", flush=True)

print("CHECK 12A: Before video capture import", flush=True)
from modules import video_capture
print("CHECK 12: Video capture OK", flush=True)

from modules.database import (
    initialize_database,
    save_prediction,
    get_history,
)
print("CHECK 13: All imports OK", flush=True)



# ============================================================
# 1. PATHS AND PAGE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="SignBridge AI",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_database()


# ============================================================
# 2. WORD DISPLAY NAMES
# ============================================================

DISPLAY_NAMES = {
    "thank_you": "Thank You",
    "goodmorning": "Good Morning",
    "youareperfect": "You Are Perfect",
    "tommorow": "Tomorrow",
    "umberlla": "Umbrella",
}


def format_word(word):
    word = str(word).strip()

    if word in DISPLAY_NAMES:
        return DISPLAY_NAMES[word]

    return word.replace("_", " ").title()


# ============================================================
# 3. MESSAGE FORMATION
# ============================================================

def append_message(message):

    message = str(message).strip()

    if not message:
        return

    current = st.session_state.get("formed_message", "")

    if current and not current.endswith(" "):
        current += " "

    st.session_state.formed_message = current + message


# ============================================================
# 4. BACKGROUND AND UI DESIGN
# ============================================================

def add_background():

    background_path = ASSETS_DIR / "signbridge_background.png"

    if background_path.exists():

        encoded = base64.b64encode(
            background_path.read_bytes()
        ).decode("utf-8")

        background_css = (
            "background-image: linear-gradient(rgba(5,15,40,.88), "
            f"rgba(5,15,40,.94)), url('data:image/png;base64,{encoded}');"
        )

    else:

        background_css = (
            "background: radial-gradient(circle at top right, #173b68 0%, "
            "#09172e 45%, #050b18 100%);"
        )

    st.markdown(
        f"""
        <style>

        @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
        );

        .stApp {{
            {background_css}
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            color: #FFFFFF;
            font-family: 'Inter', sans-serif;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stSidebar"] {{
            background: rgba(5, 14, 32, .97);
            border-right: 1px solid rgba(141,235,255,.25);
        }}

        [data-testid="stSidebar"] * {{
            color: #FFFFFF;
        }}

        h1, h2, h3 {{
            color: #8DEBFF !important;
            text-shadow: 0 0 12px rgba(75,205,255,.42);
        }}

        .main-title {{
            color: #8DEBFF !important;
            font-size: 2.7rem;
            font-weight: 800;
            text-align: center;
            text-shadow: 0 0 18px rgba(75,205,255,.55);
            margin-bottom: .2rem;
        }}

        .tagline {{
            text-align: center;
            color: #FFFFFF !important;
            font-size: 1.05rem;
            font-weight: 500;
            margin-bottom: 2rem;
            text-shadow: 0 0 10px rgba(75,205,255,.35);
        }}

        .stApp p,
        .stApp label,
        .stApp [data-testid="stMarkdownContainer"] {{
            color: #FFFFFF;
        }}

        [data-testid="stRadio"] label,
        [data-testid="stRadio"] label p,
        [data-testid="stRadio"] label span,
        [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p {{
            color: #FFFFFF !important;
            opacity: 1 !important;
            font-size: 15px !important;
            font-weight: 600 !important;
        }}

        [data-testid="stRadio"] > div {{
            background: rgba(15, 35, 65, .90) !important;
            padding: 12px !important;
            border: 1px solid rgba(141,235,255,.25);
            border-radius: 12px !important;
        }}

        [data-testid="stRadio"] input {{
            accent-color: #8DEBFF !important;
        }}

        [data-testid="stAlert"] {{
            background: rgba(9, 45, 65, .98) !important;
            border: 1px solid #25C9A8 !important;
            border-radius: 12px !important;
        }}

        [data-testid="stAlert"] * {{
            color: #FFFFFF !important;
            opacity: 1 !important;
            font-weight: 650 !important;
        }}

        [data-testid="stAlert"] svg {{
            fill: #8DEBFF !important;
            color: #8DEBFF !important;
        }}

        [data-testid="stMetric"] {{
            background: rgba(15, 38, 70, .98) !important;
            border: 1px solid #35BFEA !important;
            border-radius: 14px !important;
            padding: 18px !important;
            box-shadow: 0 0 14px rgba(53,191,234,.12);
        }}

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {{
            color: #8DEBFF !important;
            font-size: 15px !important;
            font-weight: 700 !important;
            opacity: 1 !important;
        }}

        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            color: #FFFFFF !important;
            font-size: 2.3rem !important;
            font-weight: 800 !important;
            opacity: 1 !important;
        }}

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: #DCEBFF !important;
            opacity: 1 !important;
        }}

        .formed-box {{
            background: rgba(7, 23, 45, .96);
            border: 1px solid #46c8ef;
            border-radius: 14px;
            padding: 18px;
            min-height: 62px;
            color: #FFFFFF;
            font-size: 1.35rem;
            font-weight: 700;
            overflow-wrap: anywhere;
            box-shadow: 0 0 14px rgba(70,200,239,.2);
        }}

        div.stButton > button {{
            background: linear-gradient(90deg, #1676c5, #6547c8) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(141,235,255,.5) !important;
            border-radius: 10px !important;
            font-weight: 650 !important;
            min-height: 2.65rem;
        }}

        div.stButton > button p {{
            color: #FFFFFF !important;
        }}

        div.stButton > button:hover {{
            border: 1px solid #8DEBFF !important;
            box-shadow: 0 0 12px rgba(75,205,255,.35);
        }}

        [data-testid="stFileUploader"] {{
            background: rgba(9, 28, 53, .85) !important;
            border: 1px dashed rgba(141,235,255,.65) !important;
            border-radius: 12px !important;
            padding: 10px !important;
        }}

        [data-testid="stFileUploader"] section button,
        [data-testid="stFileUploader"] button {{
            background: linear-gradient(90deg, #1676c5, #6547c8) !important;
            color: #FFFFFF !important;
            border: 1px solid #8DEBFF !important;
            border-radius: 9px !important;
            font-weight: 650 !important;
        }}

        [data-testid="stFileUploader"] button span,
        [data-testid="stFileUploader"] button p {{
            color: #FFFFFF !important;
        }}

        [data-testid="stFileUploader"] button svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
            stroke: #FFFFFF !important;
        }}

        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploaderDropzoneInstructions"] {{
            color: #DCEBFF !important;
        }}

        [data-testid="stCameraInput"] {{
            background: rgba(9, 28, 53, .85) !important;
            border: 1px solid rgba(141,235,255,.45) !important;
            border-radius: 14px !important;
            padding: 12px !important;
        }}

        [data-testid="stCameraInput"] button,
        [data-testid="stCameraInput"] button[kind="secondary"],
        [data-testid="stCameraInput"] button[kind="primary"] {{
            background: linear-gradient(90deg, #1676c5, #6547c8) !important;
            color: #FFFFFF !important;
            border: 2px solid #8DEBFF !important;
            border-radius: 12px !important;
            min-height: 48px !important;
            min-width: 120px !important;
            opacity: 1 !important;
            box-shadow: 0 0 12px rgba(75,205,255,.35) !important;
        }}

        [data-testid="stCameraInput"] button span,
        [data-testid="stCameraInput"] button p {{
            color: #FFFFFF !important;
            opacity: 1 !important;
            font-weight: 700 !important;
        }}

        [data-testid="stCameraInput"] button svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
            stroke: #FFFFFF !important;
            opacity: 1 !important;
        }}

        [data-testid="stCameraInput"] video {{
            border-radius: 12px !important;
            border: 1px solid rgba(141,235,255,.4) !important;
        }}

        [data-testid="stCameraInput"] button:hover {{
            border: 2px solid #FFFFFF !important;
            box-shadow: 0 0 18px rgba(75,205,255,.65) !important;
        }}

        [data-testid="stDownloadButton"] button {{
            background: linear-gradient(90deg, #1676c5, #6547c8) !important;
            color: #FFFFFF !important;
            border: 1px solid #8DEBFF !important;
            border-radius: 10px !important;
            font-weight: 650 !important;
            min-height: 2.65rem;
        }}

        [data-testid="stDownloadButton"] button span,
        [data-testid="stDownloadButton"] button p {{
            color: #FFFFFF !important;
        }}

        [data-testid="stDownloadButton"] button svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
            stroke: #FFFFFF !important;
        }}

        [data-baseweb="select"] > div {{
            background: rgba(9, 28, 53, .96) !important;
            color: #FFFFFF !important;
        }}

        [data-baseweb="select"] * {{
            color: #FFFFFF !important;
        }}

        .footer {{
            color: #DCEBFF;
            text-align: center;
            font-size: .85rem;
            padding: 28px 0 10px 0;
        }}

        </style>
        """,
        unsafe_allow_html=True,
    )
    # ============================================================
# 5. ALPHABET MODEL
# ============================================================

@st.cache_resource
def get_alphabet_model():

    model_path = BASE_DIR / "signbridge_model_improved.keras"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Alphabet model not found: {model_path}"
        )

    return tf.keras.models.load_model(model_path)


@st.cache_data
def get_alphabet_classes():

    classes_path = BASE_DIR / "class_names.json"

    if not classes_path.exists():
        raise FileNotFoundError(
            f"Alphabet class file not found: {classes_path}"
        )

    with open(classes_path, "r", encoding="utf-8") as file:
        names = json.load(file)

    if isinstance(names, dict):
        names = list(names.values())

    return [str(item) for item in names]


# ============================================================
# 6. MEDIAPIPE HAND LANDMARK DETECTOR
# ============================================================

@st.cache_resource
def get_hand_detector():

    model_path = MODELS_DIR / "hand_landmarker.task"

    if not model_path.exists():
        raise FileNotFoundError(
            f"MediaPipe hand model not found: {model_path}"
        )

    base_options = python.BaseOptions(
        model_asset_path=str(model_path)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    return vision.HandLandmarker.create_from_options(options)


# ============================================================
# 7. DRAW HAND SKELETON
# ============================================================

def draw_hand_landmarks(image):

    """
    Detects hands using MediaPipe and draws:
    - Green landmark points
    - Blue connecting lines

    Returns:
    - Annotated PIL image
    - Number of detected hands
    """

    rgb_image = np.asarray(
        image.convert("RGB")
    ).copy()

    height, width = rgb_image.shape[:2]

    detector = get_hand_detector()

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    detection_result = detector.detect(mp_image)

    annotated_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2BGR
    )

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    detected_hands = len(
        detection_result.hand_landmarks
    )

    for hand_landmarks in detection_result.hand_landmarks:

        points = []

        for landmark in hand_landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))

            points.append((x, y))

        for start, end in connections:

            if start < len(points) and end < len(points):

                cv2.line(
                    annotated_image,
                    points[start],
                    points[end],
                    (255, 100, 0),
                    3,
                    cv2.LINE_AA
                )

        for point in points:

            cv2.circle(
                annotated_image,
                point,
                5,
                (0, 255, 0),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                annotated_image,
                point,
                7,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    annotated_rgb = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    return Image.fromarray(annotated_rgb), detected_hands


# ============================================================
# 8. ALPHABET PREDICTION
# ============================================================

def predict_alphabet(image, square_crop=True):

    model = get_alphabet_model()
    classes = get_alphabet_classes()

    rgb_image = np.asarray(
        image.convert("RGB")
    )

    if square_crop:

        height, width = rgb_image.shape[:2]
        side = min(height, width)

        start_x = (width - side) // 2
        start_y = (height - side) // 2

        rgb_image = rgb_image[
            start_y:start_y + side,
            start_x:start_x + side
        ]

    resized_image = cv2.resize(
        rgb_image,
        (100, 100),
        interpolation=cv2.INTER_AREA
    )

    array = resized_image.astype(
        np.float32
    ) / 255.0

    array = np.expand_dims(
        array,
        axis=0
    )

    probabilities = model.predict(
        array,
        verbose=0
    )[0]

    if len(probabilities) != len(classes):
        raise ValueError(
            "Model output and class names do not match."
        )

    index = int(
        np.argmax(probabilities)
    )

    predicted_letter = classes[index]
    confidence = float(probabilities[index])

    return predicted_letter, confidence, resized_image


# ============================================================
# 9. COMMON WORD RESULT
# ============================================================

def show_word_result(
    prediction,
    confidence,
    recognition_type
):

    readable = format_word(prediction)

    st.success(
        f"Recognised sign: {readable}"
    )

    st.metric(
        "Model Confidence",
        f"{confidence * 100:.2f}%"
    )

    st.caption(
        "Prediction is based on the trained dataset. Results can vary "
        "with lighting, camera angle, signing speed, and signer."
    )

    save_prediction(
        recognition_type,
        readable,
        confidence * 100
    )

    st.session_state.pending_word = readable


# ============================================================
# 10. VIDEO FRAME EXTRACTION
# ============================================================

def get_video_frames(uploaded_file):

    suffix = Path(
        uploaded_file.name
    ).suffix or ".mp4"

    video_bytes = uploaded_file.getvalue()
    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            temp.write(video_bytes)
            temp_path = temp.name

        capture = cv2.VideoCapture(temp_path)

        if not capture.isOpened():

            raise ValueError(
                "Could not open this video. Try another MP4/AVI/MOV file."
            )

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames < 16:

            capture.release()

            raise ValueError(
                "Please upload a video containing at least 16 readable frames."
            )

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            16,
            dtype=int
        )

        frames = []

        for frame_index in frame_indices:

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index)
            )

            success, frame = capture.read()

            if success and frame is not None:
                frames.append(frame)

        capture.release()

        if len(frames) != 16:

            raise ValueError(
                f"Only {len(frames)} frames could be read. "
                "Please try another video."
            )

        return frames

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
            # ============================================================
# 11. LIVE VIDEO FRAME EXTRACTION
# ============================================================

def get_live_video_frames():

    returned_context = video_capture.show_video_camera()

    if returned_context is None:
        return []

    processor = getattr(
        returned_context,
        "video_processor",
        None
    )

    if processor is None:
        return []

    if hasattr(processor, "get_frames"):

        return processor.get_frames(16)

    return []


# ============================================================
# 12. RECOGNITION HISTORY
# ============================================================

def render_history():

    st.title("Recognition History")

    st.caption(
        "View your previous Indian Sign Language recognition results."
    )

    records = get_history()

    if not records:

        st.info(
            "No recognition history is available yet."
        )

        return

    frame = pd.DataFrame(
        records,
        columns=[
            "ID",
            "Recognition Type",
            "Predicted Result",
            "Confidence (%)",
            "Created At",
        ],
    )

    styled_frame = (
        frame.style
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#173B68"),
                    ("color", "#8DEBFF"),
                    ("border", "1px solid #294568"),
                    ("padding", "12px"),
                    ("text-align", "left"),
                ],
            },
            {
                "selector": "td",
                "props": [
                    ("background-color", "#09172E"),
                    ("color", "#FFFFFF"),
                    ("border", "1px solid #294568"),
                    ("padding", "10px"),
                ],
            },
            {
                "selector": "table",
                "props": [
                    ("border-collapse", "collapse"),
                    ("width", "100%"),
                ],
            },
        ])
        .hide(axis="index")
    )

    st.table(styled_frame)

    csv_data = frame.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download History as CSV",
        data=csv_data,
        file_name="signbridge_recognition_history.csv",
        mime="text/csv",
    )


# ============================================================
# 13. START APPLICATION
# ============================================================

add_background()


if "formed_message" not in st.session_state:
    st.session_state.formed_message = ""

if "last_alphabet_prediction" not in st.session_state:
    st.session_state.last_alphabet_prediction = ""

if "pending_word" not in st.session_state:
    st.session_state.pending_word = ""

if "camera_photo_reset" not in st.session_state:
    st.session_state.camera_photo_reset = 0

if "camera_prediction" not in st.session_state:
    st.session_state.camera_prediction = ""

if "camera_confidence" not in st.session_state:
    st.session_state.camera_confidence = None


# ============================================================
# 14. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🤟 SignBridge AI")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Recognition History"]
)

if page == "Recognition History":

    render_history()
    st.stop()


# ============================================================
# 15. HOME PAGE HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤟 SignBridge AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="tagline">'
    'Recognize Indian Sign Language alphabets and common words using AI'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# 16. RECOGNITION METHOD SELECTION
# ============================================================

st.markdown("### Choose Recognition Method")

recognition_method = st.radio(
    "Choose Recognition Method",
    [
        "Upload Image",
        "Camera",
        "Common Word Video",
        "Upload Video",
    ],
    horizontal=True,
    label_visibility="collapsed",
)


# ============================================================
# 17. UPLOAD IMAGE - ALPHABET RECOGNITION
# ============================================================

if recognition_method == "Upload Image":

    st.markdown("### Alphabet Recognition — Upload Image")

    uploaded_image = st.file_uploader(
        "Upload an image of one ISL alphabet sign",
        type=["png", "jpg", "jpeg"],
        key="alphabet_image",
        accept_multiple_files=False
    )

    if uploaded_image is not None:

        image = Image.open(
            uploaded_image
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded sign",
            width=320
        )

        if st.button(
            "Recognize Alphabet",
            key="recognize_image"
        ):

            try:

                with st.spinner("Recognizing alphabet..."):

                    predicted_letter, confidence, _ = (
                        predict_alphabet(image)
                    )

                st.success(
                    f"Predicted Alphabet: {predicted_letter.upper()}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.2f}%"
                )

                save_prediction(
                    "Upload Image",
                    predicted_letter.upper(),
                    confidence * 100
                )

                st.session_state.last_alphabet_prediction = (
                    predicted_letter.upper()
                )

            except Exception as error:

                st.error(
                    f"Recognition failed: {error}"
                )

        if st.session_state.last_alphabet_prediction:

            if st.button(
                "Add Letter to Message",
                key="add_image_letter"
            ):

                st.session_state.formed_message += (
                    st.session_state.last_alphabet_prediction
                )

                st.session_state.last_alphabet_prediction = ""

                st.rerun()


# ============================================================
# 18. CAMERA - MANUAL ALPHABET CAPTURE
# ============================================================

elif recognition_method == "Camera":

    st.markdown("### Alphabet Recognition — Take Photo")

    st.info(
        "Position your hand clearly in front of the camera. "
        "Click Take Photo when your sign is ready."
    )

    camera_image = st.camera_input(
        "Take a photo of your sign",
        key=f"alphabet_camera_{st.session_state.camera_photo_reset}"
    )

    if camera_image is not None:

        image = Image.open(
            camera_image
        ).convert("RGB")

        st.image(
            image,
            caption="Captured sign",
            width=320
        )

        col1, col2 = st.columns(2)

        with col1:

            recognize_camera = st.button(
                "Recognize Alphabet",
                key="recognize_camera",
                use_container_width=True
            )

        with col2:

            retake_camera = st.button(
                "Retake Photo",
                key="retake_camera",
                use_container_width=True
            )

        if retake_camera:

            st.session_state.camera_photo_reset += 1

            st.session_state.camera_prediction = ""
            st.session_state.camera_confidence = None
            st.session_state.last_alphabet_prediction = ""

            st.rerun()

        if recognize_camera:

            try:

                with st.spinner("Recognizing alphabet..."):

                    predicted_letter, confidence, _ = (
                        predict_alphabet(
                            image,
                            square_crop=False
                        )
                    )

                st.session_state.camera_prediction = (
                    predicted_letter.upper()
                )

                st.session_state.camera_confidence = confidence

                st.session_state.last_alphabet_prediction = (
                    predicted_letter.upper()
                )

                save_prediction(
                    "Camera",
                    predicted_letter.upper(),
                    confidence * 100
                )

            except Exception as error:

                st.error(
                    f"Recognition failed: {error}"
                )

        if st.session_state.camera_prediction:

            st.success(
                "Predicted Alphabet: "
                + st.session_state.camera_prediction
            )

            st.metric(
                "Model Confidence",
                f"{st.session_state.camera_confidence * 100:.2f}%"
            )

            if st.button(
                "Add Letter to Message",
                key="add_camera_letter"
            ):

                st.session_state.formed_message += (
                    st.session_state.camera_prediction
                )

                st.session_state.camera_prediction = ""
                st.session_state.camera_confidence = None
                st.session_state.last_alphabet_prediction = ""

                st.rerun()
                # ============================================================
# 19. COMMON WORD VIDEO - LIVE CAMERA
# ============================================================

elif recognition_method == "Common Word Video":

    st.markdown("### Common Word Recognition — Live Camera")

    st.write(
        "Allow camera access, perform one complete sign, "
        "and let the camera capture the movement."
    )

    try:

        live_frames = get_live_video_frames()

        if st.button(
            "Recognize Captured Sign",
            key="recognize_live_word"
        ):

            if len(live_frames) < 16:

                st.warning(
                    "Not enough camera frames are available yet. "
                    "Keep the camera running and try again."
                )

            else:

                with st.spinner("Recognizing sign..."):

                    predicted_word, confidence = predict_word(
                        live_frames[-16:]
                    )

                show_word_result(
                    predicted_word,
                    confidence,
                    "Common Word Video"
                )

    except Exception as error:

        st.error(
            f"Live camera recognition error: {error}"
        )


# ============================================================
# 20. UPLOAD VIDEO - COMMON WORD RECOGNITION
# ============================================================

elif recognition_method == "Upload Video":

    st.markdown("### Common Word Recognition — Upload Video")

    uploaded_video = st.file_uploader(
        "Upload a video showing one complete ISL word sign",
        type=["mp4", "avi", "mov"],
        key="word_video",
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button(
            "Recognize Word",
            key="recognize_uploaded_word"
        ):

            try:

                with st.spinner(
                    "Reading video and recognizing sign..."
                ):

                    frames = get_video_frames(
                        uploaded_video
                    )

                    predicted_word, confidence = predict_word(
                        frames
                    )

                show_word_result(
                    predicted_word,
                    confidence,
                    "Upload Video"
                )

            except Exception as error:

                st.error(
                    f"Video recognition failed: {error}"
                )


# ============================================================
# 21. ADD RECOGNIZED WORD TO MESSAGE
# ============================================================

if st.session_state.pending_word:

    st.success(
        f"Recognised word: {st.session_state.pending_word}"
    )

    if st.button(
        "Add Prediction to Message",
        key="add_pending_word"
    ):

        append_message(
            st.session_state.pending_word
        )

        st.session_state.pending_word = ""

        st.rerun()


# ============================================================
# 22. MESSAGE FORMATION
# ============================================================

st.divider()

st.markdown("## Message Formation")

st.caption(
    "Build a message using recognised alphabet letters "
    "or the available common-word signs."
)

safe_message = html.escape(
    st.session_state.formed_message
)

st.markdown(
    f'<div class="formed-box">'
    f'{safe_message or "Your message will appear here..."}'
    f'</div>',
    unsafe_allow_html=True,
)


col1, col2 = st.columns(2)

with col1:

    if st.button(
        "Remove Last Character",
        use_container_width=True
    ):

        st.session_state.formed_message = (
            st.session_state.formed_message[:-1]
        )

        st.rerun()


with col2:

    if st.button(
        "Clear Message",
        use_container_width=True
    ):

        st.session_state.formed_message = ""

        st.rerun()


# ============================================================
# 23. ADD COMMON WORD MANUALLY
# ============================================================

st.markdown("### Add a Common Word")

available_words = list(word_classes)

selected_word = st.selectbox(
    "Select a sign",
    options=available_words,
    format_func=format_word,
    key="common_word_dropdown",
)

if st.button("Add Selected Sign to Message"):

    append_message(
        format_word(selected_word)
    )

    st.rerun()


# ============================================================
# 24. FOOTER
# ============================================================

st.markdown(
    '<div class="footer">'
    'SignBridge AI • Indian Sign Language Recognition'
    '</div>',
    unsafe_allow_html=True,
)
