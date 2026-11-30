from pathlib import Path
import numpy as np
from PIL import Image

from features import extract_fused_features


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "reference"
OUTPUT_FILE = ROOT / "data" / "processed" / "cbir_index.npz"

CLASSES = ["FN", "-N", "-P", "-K"]

feature_vectors = []
image_paths = []
labels = []

for class_name in CLASSES:
    class_dir = DATA_DIR / class_name

    for image_path in class_dir.iterdir():
        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            features = extract_fused_features(image)

            feature_vectors.append(features)
            image_paths.append(str(image_path.relative_to(ROOT)))
            labels.append(class_name)

            print(f"Processed: {image_path.name} ({class_name})")

        except Exception as e:
            print(f"Skipped {image_path.name}: {e}")

feature_vectors = np.array(feature_vectors, dtype=np.float32)
image_paths = np.array(image_paths)
labels = np.array(labels)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT_FILE,
    features=feature_vectors,
    paths=image_paths,
    labels=labels
)

print("\nIndex built successfully.")
print("Feature matrix shape:", feature_vectors.shape)
print("Total indexed images:", len(image_paths))
print("Saved to:", OUTPUT_FILE)