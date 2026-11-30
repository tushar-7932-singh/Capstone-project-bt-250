
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "reference"

CLASSES = ["FN", "-N", "-P", "-K"]
image_files = []

for class_name in CLASSES:
    class_dir = DATA_DIR / class_name

    for image_path in class_dir.iterdir():
        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            image_files.append(image_path)

hash_groups = {}

for image_path in image_files:
    try:
        file_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        hash_groups.setdefault(file_hash, []).append(image_path)
    except Exception as e:
        print(f"Could not read {image_path.name}: {e}")

duplicates_found = False

print("\n========== EXACT DUPLICATE CHECK ==========\n")

for file_hash, paths in hash_groups.items():
    if len(paths) > 1:
        duplicates_found = True
        print("Duplicate group:")
        for path in paths:
            print("  ", path.relative_to(ROOT))
        print()

if not duplicates_found:
    print("No exact duplicate files found.")

print("Total images checked:", len(image_files))
print("Unique file hashes:", len(hash_groups))
print("Duplicate groups:", sum(1 for group in hash_groups.values() if len(group) > 1))
