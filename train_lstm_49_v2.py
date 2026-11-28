
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

FEATURE_PATH = Path("models/amrita_50_fixed_X_features.npy")
LABEL_PATH = Path("models/amrita_50_fixed_y_labels.npy")
CLASS_PATH = Path("models/amrita_50_fixed_class_names.npy")

MODEL_PATH = Path("models/signbridge_lstm_49_v2.keras")

CLASS_OUTPUT = Path("models/class_names_49_v2.npy")
PREDICTION_PATH = Path("models/test_predictions_49_v2.npy")
ACTUAL_PATH = Path("models/test_actual_49_v2.npy")

EPOCHS = 70
BATCH_SIZE = 16
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading existing dataset...")

X = np.load(FEATURE_PATH).astype(np.float32)
y = np.load(LABEL_PATH)
class_names = np.load(CLASS_PATH)

assert X.shape[0] == len(y)
assert X.shape[1:] == (16, 1280)
assert len(np.unique(y)) == len(class_names)
assert np.isfinite(X).all()

print("Features:", X.shape)
print("Classes:", len(class_names))

# ==========================================
# 3. ORIGINAL STRATIFIED SPLIT
# ==========================================

print("\nCreating original train/test split...")

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y_train_full
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# ==========================================
# 4. CLASS-SPECIFIC WEIGHTS
# ==========================================

unique_classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=unique_classes,
    y=y_train
)

class_weights = {
    int(c): float(w)
    for c, w in zip(unique_classes, weights)
}

# Give a modest additional weight to frequently
# misclassified classes identified in the baseline.

priority_words = {
    "stop", "work", "nose", "teacher", "afternoon",
    "youareperfect", "name", "drinking", "dog", "grey",
    "tommorow", "hand", "hello", "write"
}

for class_id, word in enumerate(class_names):
    if str(word) in priority_words:
        class_weights[class_id] *= 1.15

print("\nClass weights prepared.")

# ==========================================
# 5. TEMPORAL FEATURE AUGMENTATION
# ==========================================

def augment_features(features):
    """
    Apply small temporal and feature variations
    to training sequences only.
    """

    augmented = features.copy()

    # Small Gaussian feature noise
    noise = np.random.normal(
        loc=0.0,
        scale=0.003,
        size=augmented.shape
    ).astype(np.float32)

    augmented += noise

    # Small temporal shift
    shift = np.random.choice([-1, 0, 1])

    if shift == -1:
        augmented = np.concatenate(
            [augmented[1:], augmented[-1:]],
            axis=0
        )

    elif shift == 1:
        augmented = np.concatenate(
            [augmented[:1], augmented[:-1]],
            axis=0
        )

    return augmented


print("\nCreating augmented training samples...")

X_augmented = []
y_augmented = []

for features, label in zip(X_train, y_train):

    # Keep original sample
    X_augmented.append(features)
    y_augmented.append(label)

    # One augmented version per training sample
    X_augmented.append(
        augment_features(features)
    )
    y_augmented.append(label)

X_augmented = np.asarray(
    X_augmented,
    dtype=np.float32
)

y_augmented = np.asarray(y_augmented)

print("Original training samples:", len(X_train))
print("Augmented training samples:", len(X_augmented))

# ==========================================
# 6. BUILD MODEL
# ==========================================

print("\nBuilding V2 LSTM model...")

model = Sequential([
    Input(shape=(16, 1280)),

    LSTM(
        128,
        return_sequences=True
    ),

    Dropout(0.30),

    LSTM(64),

    BatchNormalization(),

    Dropout(0.30),

    Dense(
        64,
        activation="relu"
    ),

    Dropout(0.20),

    Dense(
        len(class_names),
        activation="softmax"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 7. CALLBACKS
# ==========================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=0.00001,
        verbose=1
    ),

    ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\nStarting V2 training...\n")

history = model.fit(
    X_augmented,
    y_augmented,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ==========================================
# 9. LOAD BEST MODEL
# ==========================================

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

# ==========================================
# 10. EVALUATION
# ==========================================

print("\nEvaluating V2 model...")

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

probabilities = best_model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(probabilities, axis=1)

print("\n================================")
print("V2 MODEL RESULTS")
print("================================")

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )
)

# ==========================================
# 11. SAVE RESULTS
# ==========================================

np.save(CLASS_OUTPUT, class_names)
np.save(PREDICTION_PATH, y_pred)
np.save(ACTUAL_PATH, y_test)

print("\n================================")
print("V2 TRAINING COMPLETED")
print("================================")

print("Model:", MODEL_PATH)
print("Classes:", CLASS_OUTPUT)
print("Predictions:", PREDICTION_PATH)
print("Correct predictions:", np.sum(y_pred == y_test))
print("Total test samples:", len(y_test))
print(f"Accuracy: {test_accuracy * 100:.2f}%")

print("\nOriginal model and dataset remain unchanged.")
