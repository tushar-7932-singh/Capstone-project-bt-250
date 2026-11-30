
from pathlib import Path
import numpy as np

from backend.features import extract_fused_features


ROOT = Path(__file__).resolve().parent.parent
INDEX_FILE = ROOT / "data" / "processed" / "cbir_index.npz"


# Load the precomputed reference index
index = np.load(INDEX_FILE, allow_pickle=True)

reference_features = index["features"]
reference_paths = index["paths"]
reference_labels = index["labels"]


def retrieve_similar_images(query_image, top_k=5):
    query_features = extract_fused_features(query_image)

    # Normalize reference and query feature vectors
    normalized_references = reference_features / (
        np.linalg.norm(reference_features, axis=1, keepdims=True) + 1e-8
    )
    normalized_query = query_features / (
        np.linalg.norm(query_features) + 1e-8
    )

    # Calculate cosine similarity
    similarities = normalized_references @ normalized_query

    # Get indices of top matching images
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for idx in top_indices:
        results.append({
            "path": str(ROOT / reference_paths[idx]),
            "label": str(reference_labels[idx]),
            "similarity": float(similarities[idx])
        })

    return results


def predict_category(results):
    scores = {}

    for result in results:
        label = result["label"]
        scores.setdefault(label, []).append(result["similarity"])

    average_scores = {
        label: sum(values) / len(values)
        for label, values in scores.items()
    }

    predicted_label = max(average_scores, key=average_scores.get)

    return predicted_label
