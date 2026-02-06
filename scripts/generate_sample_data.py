from __future__ import annotations

from pathlib import Path

import numpy as np


def write_pgm(path: Path, arr: np.ndarray) -> None:
    h, w = arr.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(arr.astype(np.uint8).tobytes())


def build_image(phi: int, theta: int, size: int = 64) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size / 2.0) + (theta - 10) * 2.0
    cy = (size / 2.0) + (phi - 10) * 2.0
    radial = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    base = 180.0 - radial * 6.0
    stripe = 30.0 * np.sin((xx + phi * 2.0) * 0.35) + 20.0 * np.cos((yy + theta) * 0.27)
    img = np.clip(base + stripe + 40.0, 0, 255)
    return img.astype(np.uint8)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    img_dir = root / "data/sample/rabbit_min/img"
    vs_dir = root / "data/sample/rabbit_min/vs_img"
    nodes = [(15, phi, theta) for phi in (9, 10, 11) for theta in (9, 10, 11)]

    for r, phi, theta in nodes:
        arr = build_image(phi, theta)
        write_pgm(img_dir / f"{r}_{phi}_{theta}.pgm", arr)

    # Query / sample images
    center = build_image(10, 10)
    right = build_image(10, 11)
    up = build_image(9, 10)
    write_pgm(vs_dir / "15_10_10.pgm", center)
    write_pgm(vs_dir / "15_10_11.pgm", right)
    write_pgm(vs_dir / "15_9_10.pgm", up)


if __name__ == "__main__":
    main()

