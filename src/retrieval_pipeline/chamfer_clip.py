from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_edge(
    path: str | Path,
    out_size: int = 512,
    roi_size: int = 200,
    canny_low: int = 50,
    canny_high: int = 150,
) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA)
    x0 = (out_size - roi_size) // 2
    y0 = x0
    roi = img[y0 : y0 + roi_size, x0 : x0 + roi_size]
    return cv2.Canny(roi, canny_low, canny_high)


def chamfer_distance(edge_a: np.ndarray, edge_b: np.ndarray) -> float:
    dt_b = cv2.distanceTransform(255 - edge_b, cv2.DIST_L2, 3)
    d_ab = dt_b[edge_a > 0].mean() if np.any(edge_a > 0) else float("inf")
    dt_a = cv2.distanceTransform(255 - edge_a, cv2.DIST_L2, 3)
    d_ba = dt_a[edge_b > 0].mean() if np.any(edge_b > 0) else float("inf")
    return float(0.5 * (d_ab + d_ba))


def chamfer_for_images(path_a: str | Path, path_b: str | Path, **kwargs: int) -> float:
    edge_a = load_edge(path_a, **kwargs)
    edge_b = load_edge(path_b, **kwargs)
    return chamfer_distance(edge_a, edge_b)


def clip_similarity(path_a: str | Path, path_b: str | Path, device: str = "cpu") -> float:
    try:
        import clip
        import torch
        from PIL import Image
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("CLIP dependencies are not installed.") from exc

    model, preprocess = clip.load("ViT-L/14", device)
    model.eval()
    img_a = preprocess(Image.open(path_a)).unsqueeze(0).to(device)
    img_b = preprocess(Image.open(path_b)).unsqueeze(0).to(device)
    with torch.no_grad():
        feat_a = model.encode_image(img_a)
        feat_b = model.encode_image(img_b)
    feat_a = feat_a / feat_a.norm(dim=-1, keepdim=True)
    feat_b = feat_b / feat_b.norm(dim=-1, keepdim=True)
    return float((feat_a @ feat_b.T).cpu().squeeze())


def _main() -> None:
    parser = argparse.ArgumentParser(description="Compute chamfer and optional CLIP similarity")
    parser.add_argument("img1")
    parser.add_argument("img2")
    parser.add_argument("--out-size", type=int, default=512)
    parser.add_argument("--roi-size", type=int, default=200)
    parser.add_argument("--canny-low", type=int, default=50)
    parser.add_argument("--canny-high", type=int, default=150)
    parser.add_argument("--with-clip", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    result = {
        "img1": str(Path(args.img1).resolve()),
        "img2": str(Path(args.img2).resolve()),
        "chamfer": chamfer_for_images(
            args.img1,
            args.img2,
            out_size=args.out_size,
            roi_size=args.roi_size,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
        ),
    }
    if args.with_clip:
        result["clip_similarity"] = clip_similarity(args.img1, args.img2, device=args.device)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _main()

