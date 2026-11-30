
from PIL import Image
import numpy as np

from features import (
    extract_deep_features,
    extract_hsv_features,
    extract_lbp_features,
    extract_fused_features,
)

# Create a dummy RGB image for testing
dummy_image = Image.new("RGB", (224, 224), color=(100, 180, 80))

deep = extract_deep_features(dummy_image)
hsv = extract_hsv_features(dummy_image)
lbp = extract_lbp_features(dummy_image)
fused = extract_fused_features(dummy_image)

print("Deep feature shape:", deep.shape)
print("HSV feature shape:", hsv.shape)
print("LBP feature shape:", lbp.shape)
print("Fused feature shape:", fused.shape)
print("Feature extraction test completed successfully.")
