
import cv2
import numpy as np
import mediapipe as mp

from pathlib import Path

# ==========================================
# MEDIAPIPE HAND LANDMARKER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

hand_detector = HandLandmarker.create_from_options(options)


# ==========================================
# HAND DETECTION AND CROPPING
# ==========================================

def crop_hand(frame, margin=0.25):

    if frame is None:
        return None

    height, width = frame.shape[:2]

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = hand_detector.detect(mp_image)

    if not result.hand_landmarks:
        return None

    landmarks = result.hand_landmarks[0]

    x_values = [int(point.x * width) for point in landmarks]
    y_values = [int(point.y * height) for point in landmarks]

    x_min = min(x_values)
    x_max = max(x_values)
    y_min = min(y_values)
    y_max = max(y_values)

    box_width = x_max - x_min
    box_height = y_max - y_min

    x_min = max(0, int(x_min - box_width * margin))
    x_max = min(width, int(x_max + box_width * margin))

    y_min = max(0, int(y_min - box_height * margin))
    y_max = min(height, int(y_max + box_height * margin))

    if x_max <= x_min or y_max <= y_min:
        return None

    cropped = frame[y_min:y_max, x_min:x_max]

    return cropped


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_frame(frame):

    cropped_hand = crop_hand(frame)

    if cropped_hand is None:
        return None

    # Convert BGR to RGB
    image = cv2.cvtColor(
        cropped_hand,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (100, 100)
    )

    image = image.astype("float32") / 255.0

    image = np.expand_dims(image, axis=0)

    return image


# ==========================================
# ALPHABET PREDICTION
# ==========================================

def predict_sign(model, frame, class_names):

    image = preprocess_frame(frame)

    if image is None:
        return "Hand not detected", 0.0

    prediction = model.predict(
        image,
        verbose=0
    )

    predicted_index = int(np.argmax(prediction[0]))

    predicted_sign = class_names[predicted_index]

    confidence = float(
        prediction[0][predicted_index]
    ) * 100

    return predicted_sign, confidence
