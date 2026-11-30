
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image

from features import extract_fused_features

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "reference"

CLASSES = ["FN", "-N", "-P", "-K"]

features = []
labels = []
seen_hashes = set()

print("Extracting features and skipping exact duplicates...\n")

for class_name in CLASSES:
    class_dir = DATA_DIR / class_name

    for image_path in class_dir.iterdir():
        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
            continue

        try:
            file_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()

            if file_hash in seen_hashes:
                print(f"Skipped duplicate: {image_path.name}")
                continue

            seen_hashes.add(file_hash)

            image = Image.open(image_path).convert("RGB")
            feature_vector = extract_fused_features(image)

            features.append(feature_vector)
            labels.append(class_name)

            print(f"Processed: {image_path.name} ({class_name})")

        except Exception as e:
            print(f"Skipped {image_path.name}: {e}")

X = np.array(features, dtype=np.float32)
y = np.array(labels)

print("\nDataset shape:", X.shape)
print("Total unique images:", len(y))


# Create one shared train/test split
indices = np.arange(len(y))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.25,
    stratify=y,
    random_state=42
)

X_train = X[train_indices]
X_test = X[test_indices]
y_train = y[train_indices]
y_test = y[test_indices]

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))


# Method A: CBIR similarity-based prediction
cbir_predictions = []

for test_feature in X_test:

    similarities = np.dot(X_train, test_feature) / (
        np.linalg.norm(X_train, axis=1)
        * np.linalg.norm(test_feature)
        + 1e-10
    )

    top_indices = np.argsort(similarities)[-5:][::-1]

    class_scores = {}

    for index in top_indices:
        label = y_train[index]
        class_scores.setdefault(label, []).append(
            float(similarities[index])
        )

    average_scores = {
        label: np.mean(scores)
        for label, scores in class_scores.items()
    }

    prediction = max(average_scores, key=average_scores.get)
    cbir_predictions.append(prediction)


# Method B: SVM classifier
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced"
    ))
])

print("\nTraining SVM...")
model.fit(X_train, y_train)

svm_predictions = model.predict(X_test)


# Compare results
print("\n========== CBIR RESULTS ==========")

print("Accuracy:")
print(accuracy_score(y_test, cbir_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    cbir_predictions,
    labels=CLASSES,
    zero_division=0
))

print("\nConfusion Matrix:")
print("Class order:", CLASSES)
print(confusion_matrix(
    y_test,
    cbir_predictions,
    labels=CLASSES
))


print("\n========== SVM RESULTS ==========")

print("Accuracy:")
print(accuracy_score(y_test, svm_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    svm_predictions,
    labels=CLASSES,
    zero_division=0
))

print("\nConfusion Matrix:")
print("Class order:", CLASSES)
print(confusion_matrix(
    y_test,
    svm_predictions,
    labels=CLASSES
))

print("\n========== COMPARISON ==========")
print("CBIR accuracy:", accuracy_score(y_test, cbir_predictions))
print("SVM accuracy:", accuracy_score(y_test, svm_predictions))

print("\nEvaluation complete.")
