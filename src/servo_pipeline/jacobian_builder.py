from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.linalg import inv
from scipy.spatial.transform import Rotation as R

from src.shared_core.config import load_yaml, resolve_path
from src.shared_core.geometry import build_transform, node_to_stem, parse_node_stem
from src.shared_core.io import ensure_dir, image_to_roi_vector


def _parse_target(cfg: dict[str, Any], target_override: str | None) -> tuple[int, int, int]:
    if target_override is not None:
        return parse_node_stem(target_override)
    target = cfg.get("target", {})
    return int(target["r"]), int(target["phi"]), int(target["theta"])


def _resolve_dataset_paths(cfg: dict[str, Any], config_path: Path) -> tuple[Path, str, Path]:
    dataset_cfg = cfg.get("dataset", {})
    jac_cfg = cfg.get("jacobian", {})
    img_dir = resolve_path(config_path, str(dataset_cfg["image_dir"])).resolve()
    ext = str(dataset_cfg.get("ext", "jpg"))
    out_dir = resolve_path(
        config_path, str(jac_cfg.get("output_dir", "outputs/jacobian"))
    ).resolve()
    ensure_dir(out_dir)
    return img_dir, ext, out_dir


def _list_neighbor_nodes(
    target: tuple[int, int, int],
    dr_steps: list[int],
    angle_steps: list[int],
    phi_min: int,
    phi_max: int,
    theta_mod: int,
) -> list[tuple[int, int, int]]:
    r0, phi0, theta0 = target
    nodes: list[tuple[int, int, int]] = []
    seen = set()
    for dr in dr_steps:
        for m in angle_steps:
            for dphi in (-m, 0, m):
                for dtheta in (-m, 0, m):
                    if dr == 0 and dphi == 0 and dtheta == 0:
                        continue
                    r = r0 + dr
                    phi = phi0 + dphi
                    theta = (theta0 + dtheta) % theta_mod
                    if r < 1:
                        continue
                    if not (phi_min <= phi <= phi_max):
                        continue
                    key = (r, phi, theta)
                    if key not in seen:
                        seen.add(key)
                        nodes.append(key)
    return nodes


def build_jacobian(
    cfg: dict[str, Any],
    config_path: Path,
    target_override: str | None = None,
) -> dict[str, Any]:
    jac_cfg = cfg.get("jacobian", {})
    roi_size = int(jac_cfg.get("roi_size", 200))
    resize_to = jac_cfg.get("resize_to")
    resize_to = int(resize_to) if resize_to is not None else None
    grayscale = bool(jac_cfg.get("grayscale", False))
    min_neighbors = int(jac_cfg.get("min_neighbors", 8))
    dr_steps = [int(v) for v in jac_cfg.get("dr_steps", [0])]
    angle_steps = [int(v) for v in jac_cfg.get("angle_steps", [1, 5, 10])]
    phi_min = int(jac_cfg.get("phi_min", 1))
    phi_max = int(jac_cfg.get("phi_max", 179))
    theta_mod = int(jac_cfg.get("theta_mod", 360))

    target = _parse_target(cfg, target_override)
    img_dir, ext, out_dir = _resolve_dataset_paths(cfg, config_path)
    target_path = img_dir / f"{node_to_stem(target)}.{ext}"
    if not target_path.exists():
        raise FileNotFoundError(f"Target image not found: {target_path}")

    i_ref = image_to_roi_vector(
        target_path,
        roi_size=roi_size,
        resize_to=resize_to,
        grayscale=grayscale,
    )
    t_ref = build_transform(target)

    b_cols: list[np.ndarray] = []
    q_cols: list[np.ndarray] = []
    used_neighbors: list[str] = []
    for nb in _list_neighbor_nodes(
        target, dr_steps=dr_steps, angle_steps=angle_steps, phi_min=phi_min, phi_max=phi_max, theta_mod=theta_mod
    ):
        nb_path = img_dir / f"{node_to_stem(nb)}.{ext}"
        if not nb_path.exists():
            continue
        i_nb = image_to_roi_vector(
            nb_path,
            roi_size=roi_size,
            resize_to=resize_to,
            grayscale=grayscale,
        )
        b_cols.append((i_nb - i_ref).astype(np.float32))

        delta_t = inv(t_ref) @ build_transform(nb)
        dt = delta_t[:3, 3].reshape(3, 1)
        rot = R.from_matrix(delta_t[:3, :3]).as_euler("xyz", degrees=False).reshape(3, 1)
        q_cols.append(np.vstack([dt, rot]).astype(np.float32))
        used_neighbors.append(node_to_stem(nb))

    if len(b_cols) < min_neighbors:
        raise RuntimeError(
            f"Not enough neighbors: found={len(b_cols)} required={min_neighbors}"
        )

    b = np.hstack(b_cols)
    q = np.hstack(q_cols)
    jacobian = q @ np.linalg.pinv(b)

    stem = node_to_stem(target)
    jac_path = out_dir / f"{stem}.pkl"
    with jac_path.open("wb") as f:
        pickle.dump(jacobian.astype(np.float32), f, protocol=4)

    meta = {
        "target": stem,
        "target_path": str(target_path),
        "jacobian_path": str(jac_path),
        "shape": list(jacobian.shape),
        "roi_size": roi_size,
        "grayscale": grayscale,
        "resize_to": resize_to,
        "num_neighbors": len(used_neighbors),
        "neighbors": used_neighbors,
    }
    meta_path = out_dir / f"{stem}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build Jacobian from neighborhood images")
    parser.add_argument(
        "--config",
        default="configs/servo/rabbit_rgb_sample.yaml",
        help="YAML config path",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Optional target override in r_phi_theta form",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_yaml(config_path)
    result = build_jacobian(cfg=cfg, config_path=config_path, target_override=args.target)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _main()

