
import numpy as np
from pathlib import Path
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

INPUT_DIR = Path("datasets/amrita_50_processed_frames")
OUTPUT_DIR = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)

class_folders = sorted(
    [folder for folder in INPUT_DIR.iterdir() if folder.is_dir()],
    key=lambda x: x.name
)

class_names = [folder.name for folder in class_folders]

print("Total classes:", len(class_names), flush=True)

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

all_features = []
all_labels = []

print("Starting feature extraction...", flush=True)

for label, class_name in enumerate(class_names):

    video_files = sorted(
        (INPUT_DIR / class_name).glob("*.npy")
    )

    print(
        f"Processing {class_name}: {len(video_files)} videos",
        flush=True
    )

    for video_file in video_files:

        frames = np.load(video_file)

        if frames.shape != (16, 224, 224, 3):
            print("Invalid shape:", video_file.name, flush=True)
            continue

        frames = frames.astype(np.float32)
        frames = preprocess_input(frames)

        features = base_model.predict(
            frames,
            verbose=0
        )

        all_features.append(features)
        all_labels.append(label)

X = np.array(all_features, dtype=np.float32)
y = np.array(all_labels, dtype=np.int64)

np.save(OUTPUT_DIR / "amrita_50_X_features.npy", X)
np.save(OUTPUT_DIR / "amrita_50_y_labels.npy", y)
np.save(
    OUTPUT_DIR / "amrita_50_class_names.npy",
    np.array(class_names)
)

print("\nFEATURE EXTRACTION COMPLETED!", flush=True)
print("X shape:", X.shape, flush=True)
print("y shape:", y.shape, flush=True)
print("Total videos:", len(y), flush=True)
