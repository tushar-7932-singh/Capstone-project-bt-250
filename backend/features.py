
import numpy as np
import cv2
import torch
import torch.nn as nn

from PIL import Image
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


DEVICE = torch.device("cpu")

# Load pretrained MobileNetV3-Small
weights = MobileNet_V3_Small_Weights.DEFAULT
model = mobilenet_v3_small(weights=weights)

# Remove classifier for deep feature extraction
model.classifier = nn.Identity()

model = model.to(DEVICE)
model.eval()

preprocess = weights.transforms()


def to_bgr(image):
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image


def extract_deep_features(image):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    image = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        features = model(image)

    return features.cpu().numpy().flatten()


def extract_hsv_features(image):
    image = to_bgr(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
    s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256])
    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256])

    hist = np.concatenate([h_hist, s_hist, v_hist]).flatten()
    hist = hist / (hist.sum() + 1e-8)

    return hist


def extract_lbp_features(image):
    image = to_bgr(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = gray.astype(np.uint8)
    code = np.zeros_like(gray, dtype=np.uint8)

    # Compare 8 neighboring pixels with the center pixel
    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1), (1, 1), (1, 0),
        (1, -1), (0, -1)
    ]

    for bit, (dy, dx) in enumerate(neighbors):
        shifted = np.roll(gray, shift=(dy, dx), axis=(0, 1))
        code |= ((shifted >= gray).astype(np.uint8) << bit)

    hist = np.bincount(code.ravel(), minlength=256)
    hist = hist.astype(np.float32)
    hist = hist / (hist.sum() + 1e-8)

    return hist


def extract_fused_features(image):
    deep = extract_deep_features(image)
    hsv = extract_hsv_features(image)
    lbp = extract_lbp_features(image)

    deep = deep / (np.linalg.norm(deep) + 1e-8)
    hsv = hsv / (np.linalg.norm(hsv) + 1e-8)
    lbp = lbp / (np.linalg.norm(lbp) + 1e-8)

    fused = np.concatenate([deep, hsv, lbp])

    return fused.astype(np.float32)
