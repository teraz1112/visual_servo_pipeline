from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_image(path: str | Path, flag: int = cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imread(str(path), flag)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def crop_center(img: np.ndarray, roi_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h < roi_size or w < roi_size:
        raise ValueError(f"Image too small for ROI={roi_size}: {w}x{h}")
    cy, cx = h // 2, w // 2
    half = roi_size // 2
    return img[cy - half : cy + half, cx - half : cx + half]


def image_to_roi_vector(
    path: str | Path,
    roi_size: int,
    resize_to: int | None = None,
    grayscale: bool = False,
) -> np.ndarray:
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = load_image(path, flag=flag)
    if resize_to is not None:
        img = cv2.resize(img, (resize_to, resize_to), interpolation=cv2.INTER_AREA)
    roi = crop_center(img, roi_size).astype(np.float32)
    return roi.reshape(-1, 1)

