
import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path
from functools import lru_cache

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "signbridge_lstm_49_v2.keras"

CLASS_PATH = BASE_DIR / "models" / "class_names_49_v2.npy"


# =====================================================
# 2. CONFIGURATION
# =====================================================

SEQUENCE_LENGTH = 16
IMAGE_SIZE = 224
FEATURE_SIZE = 1280
NUMBER_OF_CLASSES = 49


# =====================================================
# 3. LOAD CLASS NAMES
# =====================================================

if not CLASS_PATH.exists():
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_PATH}"
    )

word_classes = np.load(
    CLASS_PATH,
    allow_pickle=True
).tolist()

word_classes = [str(word) for word in word_classes]

if len(word_classes) != NUMBER_OF_CLASSES:
    raise ValueError(
        f"Expected 49 classes, but found {len(word_classes)}"
    )


# =====================================================
# 4. LOAD LSTM MODEL
# =====================================================

@lru_cache(maxsize=1)
def get_word_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Word model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    if model.input_shape[1:] != (
        SEQUENCE_LENGTH,
        FEATURE_SIZE
    ):
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}"
        )

    if model.output_shape[-1] != NUMBER_OF_CLASSES:
        raise ValueError(
            f"Unexpected model output shape: {model.output_shape}"
        )

    return model


# =====================================================
# 5. LOAD MOBILENETV2 FEATURE EXTRACTOR
# =====================================================

@lru_cache(maxsize=1)
def get_feature_extractor():

    extractor = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    extractor.trainable = False

    return extractor


# =====================================================
# 6. PREPROCESS VIDEO FRAME
# =====================================================

def preprocess_video_frame(frame):

    if frame is None:
        raise ValueError("An empty video frame was received.")

    if not isinstance(frame, np.ndarray):
        raise ValueError("Invalid video frame format.")

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(
            "Video frame must contain 3 color channels."
        )

    # OpenCV frames are BGR.
    # Convert BGR to RGB.
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Resize to MobileNetV2 input size.
    resized = cv2.resize(
        rgb_frame,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Convert to float32.
    image = resized.astype(np.float32)

    # Apply MobileNetV2 preprocessing.
    image = preprocess_input(image)

    return image


# =====================================================
# 7. EXTRACT FEATURES FROM 16 FRAMES
# =====================================================

def extract_video_features(frames):

    if frames is None:
        raise ValueError("No video frames received.")

    frames = list(frames)

    if len(frames) != SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected exactly {SEQUENCE_LENGTH} frames, "
            f"but received {len(frames)}."
        )

    extractor = get_feature_extractor()

    processed_frames = []

    for frame in frames:

        processed = preprocess_video_frame(frame)

        processed_frames.append(processed)

    batch = np.asarray(
        processed_frames,
        dtype=np.float32
    )

    # Shape: (16, 224, 224, 3)
    features = extractor.predict(
        batch,
        verbose=0
    )

    # Shape: (16, 1280)
    if features.shape != (
        SEQUENCE_LENGTH,
        FEATURE_SIZE
    ):
        raise ValueError(
            f"Unexpected feature shape: {features.shape}"
        )

    # Add batch dimension.
    # Final shape: (1, 16, 1280)
    features = np.expand_dims(
        features,
        axis=0
    )

    return features


# =====================================================
# 8. PREDICT COMMON WORD
# =====================================================

def predict_word(frames):

    # Extract MobileNetV2 features.
    features = extract_video_features(frames)

    # Load LSTM model.
    model = get_word_model()

    # Predict word.
    predictions = model.predict(
        features,
        verbose=0
    )

    probabilities = predictions[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_word = word_classes[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    return predicted_word, confidence
