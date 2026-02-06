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
from src.shared_core.geometry import build_transform, parse_node_from_path
from src.shared_core.io import ensure_dir, image_to_roi_vector


def _maybe_true_delta(target_image: Path, sample_image: Path) -> list[float] | None:
    try:
        target = parse_node_from_path(target_image)
        sample = parse_node_from_path(sample_image)
    except ValueError:
        return None

    delta_t = inv(build_transform(target)) @ build_transform(sample)
    dt = delta_t[:3, 3].reshape(3, 1)
    rot = R.from_matrix(delta_t[:3, :3]).as_euler("xyz", degrees=False).reshape(3, 1)
    return np.vstack([dt, rot]).reshape(-1).tolist()


def run_ibvs_step(cfg: dict[str, Any], config_path: Path) -> dict[str, Any]:
    servo_cfg = cfg.get("servo", {})
    paths_cfg = cfg.get("paths", {})
    roi_size = int(servo_cfg.get("roi_size", 200))
    resize_sample_to = servo_cfg.get("resize_sample_to")
    resize_sample_to = int(resize_sample_to) if resize_sample_to is not None else None
    grayscale = bool(servo_cfg.get("grayscale", False))
    gain = float(servo_cfg.get("gain", 1.0))

    target_image = resolve_path(config_path, str(paths_cfg["target_image"])).resolve()
    sample_image = resolve_path(config_path, str(paths_cfg["sample_image"])).resolve()
    jacobian_path = resolve_path(config_path, str(paths_cfg["jacobian_path"])).resolve()

    with jacobian_path.open("rb") as f:
        jacobian = pickle.load(f)

    i_ref = image_to_roi_vector(
        target_image, roi_size=roi_size, resize_to=None, grayscale=grayscale
    )
    i_nb = image_to_roi_vector(
        sample_image,
        roi_size=roi_size,
        resize_to=resize_sample_to,
        grayscale=grayscale,
    )
    diff = i_nb - i_ref
    pred = jacobian.dot(diff)
    pred_gain = pred * gain

    result: dict[str, Any] = {
        "target_image": str(target_image),
        "sample_image": str(sample_image),
        "jacobian_path": str(jacobian_path),
        "jacobian_shape": list(np.array(jacobian).shape),
        "diff_norm": float(np.linalg.norm(diff)),
        "pred_delta": pred.reshape(-1).tolist(),
        "gain": gain,
        "pred_delta_gain": pred_gain.reshape(-1).tolist(),
    }
    true_delta = _maybe_true_delta(target_image, sample_image)
    if true_delta is not None:
        err = np.array(true_delta) - np.array(result["pred_delta"])
        result["true_delta"] = true_delta
        result["error_l2"] = float(np.linalg.norm(err))

    output_json = paths_cfg.get("output_json")
    if output_json:
        out = resolve_path(config_path, str(output_json)).resolve()
        ensure_dir(out.parent)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        result["output_json"] = str(out)
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run one IBVS prediction step.")
    parser.add_argument(
        "--config",
        default="configs/servo/ibvs_step_sample.yaml",
        help="YAML config path",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = load_yaml(config_path)
    result = run_ibvs_step(cfg, config_path=config_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _main()

