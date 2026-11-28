import numpy as np
from pathlib import Path

import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Masking
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau
)

# Load datasets separately
X_original = np.load("models/X_features.npy")
y_original = np.load("models/y_labels.npy")

X_amrita = np.load("models/amrita_X_features.npy")
y_amrita = np.load("models/amrita_y_labels.npy")

class_names = np.load("models/class_names.npy")

print("Original videos:", len(y_original))
print("Amrita videos:", len(y_amrita))

# Split each dataset separately
Xo_train, Xo_test, yo_train, yo_test = train_test_split(
    X_original, y_original,
    test_size=0.20,
    random_state=42,
    stratify=y_original
)

Xa_train, Xa_test, ya_train, ya_test = train_test_split(
    X_amrita, y_amrita,
    test_size=0.20,
    random_state=42,
    stratify=y_amrita
)

# Combine training portions
X_train = np.concatenate([Xo_train, Xa_train])
y_train = np.concatenate([yo_train, ya_train])

# Combine held-out test portions
X_test = np.concatenate([Xo_test, Xa_test])
y_test = np.concatenate([yo_test, ya_test])

# Shuffle training data
rng = np.random.default_rng(42)
indices = rng.permutation(len(X_train))

X_train = X_train[indices]
y_train = y_train[indices]

# Encode labels
lb = LabelBinarizer()
y_train_encoded = lb.fit_transform(y_train)
y_test_encoded = lb.transform(y_test)

# Calculate class weights
classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

# Build model
model = Sequential([
    Input(shape=(16, 1280)),
    Masking(mask_value=0.0),
    LSTM(64, return_sequences=True),
    Dropout(0.4),
    LSTM(32),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=0.00001
)

print("\nStarting improved training...")

history = model.fit(
    X_train,
    y_train_encoded,
    validation_split=0.20,
    epochs=50,
    batch_size=8,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Evaluate
loss, accuracy = model.evaluate(
    X_test,
    y_test_encoded,
    verbose=0
)

print("\nIMPROVED MODEL RESULTS")
print("Test loss:", loss)
print("Test accuracy:", accuracy * 100, "%")

# Classification report
predictions = model.predict(X_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

# Save new model
Path("models").mkdir(exist_ok=True)

model.save("models/signbridge_words_improved.keras")

print("\nImproved model saved successfully!")