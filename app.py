import faulthandler

# Prints a Python traceback in the logs if a native crash (segfault) happens.
faulthandler.enable()

import base64
import html
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from modules.database import (
    initialize_database,
    save_prediction,
    get_history,
)

# NOTE: cv2, pandas and tensorflow are imported lazily (inside the
# functions that need them) so a native-library conflict cannot crash
# the app at startup.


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
# 2. WORD CLASSES
# ============================================================

@st.cache_data
def get_word_classes():

    class_path = MODELS_DIR / "class_names_49_v2.npy"

    if not class_path.exists():
        return []

    classes = np.load(
        class_path,
        allow_pickle=True
    ).tolist()

    return [str(item) for item in classes]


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
# 3. LAZY WORD RECOGNITION
# ============================================================

def predict_uploaded_word(frames):

    # Load the word-recognition module only when needed.
    from modules.word_recognition import predict_word

    return predict_word(frames)


# ============================================================
# 4. ALPHABET MODEL
# ============================================================

@st.cache_resource
def get_alphabet_model():

    import tensorflow as tf

    model_path = BASE_DIR / "signbridge_model_improved.keras"

    if not model_path.exists():
        raise FileNotFoundError(
            "Alphabet model not found: " + str(model_path)
        )

    return tf.keras.models.load_model(model_path)


@st.cache_data
def get_alphabet_classes():

    class_path = BASE_DIR / "class_names.json"

    if not class_path.exists():
        raise FileNotFoundError(
            "Alphabet class file not found."
        )

    with open(class_path, "r", encoding="utf-8") as file:
        names = json.load(file)

    if isinstance(names, dict):
        names = list(names.values())

    return [str(item) for item in names]


def predict_alphabet(image, square_crop=True):

    import cv2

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

    resized = cv2.resize(
        rgb_image,
        (100, 100),
        interpolation=cv2.INTER_AREA
    )

    array = resized.astype(np.float32) / 255.0
    array = np.expand_dims(array, axis=0)

    probabilities = model.predict(
        array,
        verbose=0
    )[0]

    if len(probabilities) != len(classes):
        raise ValueError(
            "Model output and class names do not match."
        )

    index = int(np.argmax(probabilities))

    return (
        classes[index],
        float(probabilities[index]),
        resized
    )


# ============================================================
# 5. VIDEO FRAME EXTRACTION
# ============================================================

def get_video_frames(uploaded_file):

    import cv2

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
                "Could not open video. Try another MP4, AVI or MOV file."
            )

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames < 16:
            capture.release()

            raise ValueError(
                "Please upload a video with at least 16 frames."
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
                "Could not read 16 frames from this video."
            )

        return frames

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# ============================================================
# 6. MESSAGE FORMATION
# ============================================================

def append_message(message):

    message = str(message).strip()

    if not message:
        return

    current = st.session_state.get(
        "formed_message",
        ""
    )

    if current and not current.endswith(" "):
        current += " "

    st.session_state.formed_message = current + message


# ============================================================
# 7. BACKGROUND AND UI DESIGN
# ============================================================

def add_background():

    background_path = (
        ASSETS_DIR / "signbridge_background.png"
    )

    if background_path.exists():

        encoded = base64.b64encode(
            background_path.read_bytes()
        ).decode("utf-8")

        background_css = (
            "background-image: linear-gradient("
            "rgba(5,15,40,.88), rgba(5,15,40,.94)), "
            f"url('data:image/png;base64,{encoded}');"
        )

    else:

        background_css = (
            "background: radial-gradient("
            "circle at top right, #173b68 0%, "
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
            color: white;
            font-family: Inter, sans-serif;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stSidebar"] {{
            background: rgba(5,14,32,.97);
            border-right: 1px solid rgba(141,235,255,.25);
        }}

        [data-testid="stSidebar"] * {{
            color: white;
        }}

        h1, h2, h3 {{
            color: #8DEBFF !important;
        }}

        .main-title {{
            color: #8DEBFF !important;
            font-size: 2.7rem;
            font-weight: 800;
            text-align: center;
            margin-bottom: .2rem;
        }}

        .tagline {{
            text-align: center;
            color: white;
            font-size: 1.05rem;
            margin-bottom: 2rem;
        }}

        .formed-box {{
            background: rgba(7,23,45,.96);
            border: 1px solid #46c8ef;
            border-radius: 14px;
            padding: 18px;
            min-height: 62px;
            color: white;
            font-size: 1.35rem;
            font-weight: 700;
            overflow-wrap: anywhere;
        }}

        div.stButton > button {{
            background: linear-gradient(90deg,#1676c5,#6547c8);
            color: white !important;
            border: 1px solid #8DEBFF;
            border-radius: 10px;
            font-weight: 650;
            min-height: 2.65rem;
        }}

        [data-testid="stMetric"] {{
            background: rgba(15,38,70,.98);
            border: 1px solid #35BFEA;
            border-radius: 14px;
            padding: 18px;
        }}

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {{
            color: #8DEBFF !important;
        }}

        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            color: white !important;
        }}

        .footer {{
            color: #DCEBFF;
            text-align: center;
            font-size: .85rem;
            padding: 28px 0 10px;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 8. RECOGNITION HISTORY
# ============================================================

def render_history():

    import pandas as pd

    st.title("Recognition History")

    st.caption(
        "View your previous Indian Sign Language recognition results."
    )

    records = get_history()

    if not records:

        st.info("No recognition history is available yet.")
        return

    frame = pd.DataFrame(
        records,
        columns=[
            "ID",
            "Recognition Type",
            "Predicted Result",
            "Confidence (%)",
            "Created At",
        ]
    )

    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True
    )

    csv_data = frame.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇ Download History as CSV",
        data=csv_data,
        file_name="signbridge_recognition_history.csv",
        mime="text/csv"
    )


# ============================================================
# 9. START APPLICATION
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
# 10. SIDEBAR NAVIGATION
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
# 11. HOME PAGE HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤟 SignBridge AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="tagline">'
    'Recognize Indian Sign Language alphabets and common words using AI'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 12. RECOGNITION METHOD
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
    label_visibility="collapsed"
)


# ============================================================
# 13. UPLOAD IMAGE
# ============================================================

if recognition_method == "Upload Image":

    st.markdown("### Alphabet Recognition — Upload Image")

    uploaded_image = st.file_uploader(
        "Upload an image of one ISL alphabet sign",
        type=["png", "jpg", "jpeg"],
        key="alphabet_image"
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

                    letter, confidence, _ = predict_alphabet(image)

                letter = letter.upper()

                st.success(
                    f"Predicted Alphabet: {letter}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.2f}%"
                )

                save_prediction(
                    "Upload Image",
                    letter,
                    confidence * 100
                )

                st.session_state.last_alphabet_prediction = letter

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
# 14. CAMERA PHOTO
# ============================================================

elif recognition_method == "Camera":

    st.markdown("### Alphabet Recognition — Take Photo")

    st.info(
        "Position your hand clearly in front of the camera "
        "and click Take Photo."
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

            st.rerun()

        if recognize_camera:

            try:

                with st.spinner("Recognizing alphabet..."):

                    letter, confidence, _ = predict_alphabet(
                        image,
                        square_crop=False
                    )

                letter = letter.upper()

                st.session_state.camera_prediction = letter
                st.session_state.camera_confidence = confidence

                save_prediction(
                    "Camera",
                    letter,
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

                st.rerun()


# ============================================================
# 15. COMMON WORD VIDEO - TEMPORARILY DISABLED
# ============================================================

elif recognition_method == "Common Word Video":

    st.markdown("### Common Word Recognition — Live Camera")

    st.warning(
        "Live video streaming is temporarily disabled while "
        "the cloud deployment issue is being tested."
    )

    st.info(
        "Use the Upload Video option to recognize common ISL words."
    )


# ============================================================
# 16. UPLOAD VIDEO
# ============================================================

elif recognition_method == "Upload Video":

    st.markdown("### Common Word Recognition — Upload Video")

    uploaded_video = st.file_uploader(
        "Upload a video showing one complete ISL word sign",
        type=["mp4", "avi", "mov"],
        key="word_video"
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

                    frames = get_video_frames(uploaded_video)

                    predicted_word, confidence = (
                        predict_uploaded_word(frames)
                    )

                readable = format_word(predicted_word)

                st.success(
                    f"Recognised sign: {readable}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.2f}%"
                )

                save_prediction(
                    "Upload Video",
                    readable,
                    confidence * 100
                )

                st.session_state.pending_word = readable

            except Exception as error:

                st.error(
                    f"Video recognition failed: {error}"
                )


# ============================================================
# 17. ADD RECOGNIZED WORD TO MESSAGE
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
# 18. MESSAGE FORMATION
# ============================================================

st.divider()

st.markdown("## Message Formation")

st.caption(
    "Build a message using recognised alphabet letters "
    "or common-word signs."
)

safe_message = html.escape(
    st.session_state.formed_message
)

st.markdown(
    '<div class="formed-box">'
    + (safe_message or "Your message will appear here...")
    + '</div>',
    unsafe_allow_html=True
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
# 19. ADD COMMON WORD MANUALLY
# ============================================================

st.markdown("### Add a Common Word")

available_words = get_word_classes()

if available_words:

    selected_word = st.selectbox(
        "Select a sign",
        options=available_words,
        format_func=format_word,
        key="common_word_dropdown"
    )

    if st.button("Add Selected Sign to Message"):

        append_message(
            format_word(selected_word)
        )

        st.rerun()

else:

    st.warning(
        "Common word class file was not found in the models folder."
    )


# ============================================================
# 20. FOOTER
# ============================================================

st.markdown(
    '<div class="footer">'
    'SignBridge AI • Indian Sign Language Recognition'
    '</div>',
    unsafe_allow_html=True
)
