import numpy as np
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

X = np.load("models/X_features.npy")
y = np.load("models/y_labels.npy")
class_names = np.load("models/class_names.npy")

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = load_model("models/signbridge_words.keras")

predictions = model.predict(X_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

print("TEST ACCURACY:", accuracy_score(y_test, y_pred) * 100, "%")

print("\nCLASSIFICATION REPORT:\n")
print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

print("\nCONFUSION MATRIX:\n")
print(confusion_matrix(y_test, y_pred))