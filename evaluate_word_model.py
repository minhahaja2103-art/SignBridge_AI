import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load datasets
X_original = np.load("models/X_features.npy")
y_original = np.load("models/y_labels.npy")

X_amrita = np.load("models/amrita_X_features.npy")
y_amrita = np.load("models/amrita_y_labels.npy")

class_names = np.load("models/class_names.npy")

# Load trained model
model = tf.keras.models.load_model(
    "models/signbridge_words_improved.keras"
)

# Split original dataset
_, Xo_test, _, yo_test = train_test_split(
    X_original, y_original,
    test_size=0.20,
    random_state=42,
    stratify=y_original
)

# Split Amrita dataset
_, Xa_test, _, ya_test = train_test_split(
    X_amrita, y_amrita,
    test_size=0.20,
    random_state=42,
    stratify=y_amrita
)

# Function to evaluate
def evaluate_dataset(name, X, y):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    loss, accuracy = model.evaluate(
        X,
        tf.keras.utils.to_categorical(
            y, num_classes=len(class_names)
        ),
        verbose=0
    )

    predictions = model.predict(X, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Loss:", round(loss, 4))

    print("\nClassification Report:")

    print(classification_report(
        y,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    ))


# Evaluate separately
evaluate_dataset(
    "ORIGINAL DATASET TEST",
    Xo_test,
    yo_test
)

evaluate_dataset(
    "AMRITA DATASET TEST",
    Xa_test,
    ya_test
)