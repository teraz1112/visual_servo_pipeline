from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.retrieval_pipeline.chamfer_clip import chamfer_for_images, clip_similarity
from src.shared_core.config import load_yaml, resolve_path
from src.shared_core.geometry import parse_node_stem
from src.shared_core.io import ensure_dir


def _safe_norm(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    span = float(x.max() - x.min())
    if span < 1e-9:
        return np.zeros_like(x)
    return (x - x.min()) / span


def _neighbors(
    selected: Path,
    candidates: list[Path],
    r_delta: int,
    phi_delta: int,
    theta_delta: int,
) -> list[Path]:
    r0, phi0, theta0 = parse_node_stem(selected.stem)
    out: list[Path] = []
    for p in candidates:
        try:
            r, phi, theta = parse_node_stem(p.stem)
        except ValueError:
            continue
        dphi = abs(phi - phi0)
        dtheta = min((theta - theta0) % 360, (theta0 - theta) % 360)
        if abs(r - r0) <= r_delta and dphi <= phi_delta and dtheta <= theta_delta:
            out.append(p)
    return out


def run_two_stage_search(cfg: dict[str, Any], config_path: Path) -> dict[str, Any]:
    paths_cfg = cfg.get("paths", {})
    search_cfg = cfg.get("search", {})
    first_stage_dir = resolve_path(config_path, str(paths_cfg["first_stage_dir"])).resolve()
    candidate_dir = resolve_path(config_path, str(paths_cfg["candidate_dir"])).resolve()
    query_image = resolve_path(config_path, str(paths_cfg["query_image"])).resolve()
    output_json = paths_cfg.get("output_json")
    output_json_path = (
        resolve_path(config_path, str(output_json)).resolve() if output_json else None
    )

    ext = str(search_cfg.get("ext", "pgm"))
    out_size = int(search_cfg.get("out_size", 512))
    roi_size = int(search_cfg.get("roi_size", 200))
    canny_low = int(search_cfg.get("canny_low", 50))
    canny_high = int(search_cfg.get("canny_high", 150))
    r_delta = int(search_cfg.get("r_delta", 0))
    phi_delta = int(search_cfg.get("phi_delta", 25))
    theta_delta = int(search_cfg.get("theta_delta", 30))
    clip_weight = float(search_cfg.get("clip_weight", 0.8))
    use_clip = bool(search_cfg.get("use_clip", False))
    device = str(search_cfg.get("device", "cpu"))

    first_paths = sorted(first_stage_dir.glob(f"*.{ext}"))
    if not first_paths:
        raise FileNotFoundError(f"No first-stage candidates in: {first_stage_dir}")

    stage1_scores = np.array(
        [
            chamfer_for_images(
                query_image,
                p,
                out_size=out_size,
                roi_size=roi_size,
                canny_low=canny_low,
                canny_high=canny_high,
            )
            for p in first_paths
        ],
        dtype=np.float32,
    )
    best1_idx = int(np.argmin(stage1_scores))
    best1 = first_paths[best1_idx]

    all_candidates = sorted(candidate_dir.glob(f"*.{ext}"))
    neighbors = _neighbors(
        selected=best1,
        candidates=all_candidates,
        r_delta=r_delta,
        phi_delta=phi_delta,
        theta_delta=theta_delta,
    )
    if not neighbors:
        raise RuntimeError("No stage2 neighbors found.")

    chamfers = np.array(
        [
            chamfer_for_images(
                query_image,
                p,
                out_size=out_size,
                roi_size=roi_size,
                canny_low=canny_low,
                canny_high=canny_high,
            )
            for p in neighbors
        ],
        dtype=np.float32,
    )
    chamfer_norm = _safe_norm(chamfers)

    if use_clip:
        clip_sims = np.array(
            [clip_similarity(query_image, p, device=device) for p in neighbors], dtype=np.float32
        )
        clip_norm = _safe_norm(clip_sims)
        fused = clip_weight * (1.0 - clip_norm) + (1.0 - clip_weight) * chamfer_norm
    else:
        clip_sims = np.zeros_like(chamfers)
        clip_norm = np.zeros_like(chamfers)
        fused = chamfer_norm
    best2_idx = int(np.argmin(fused))
    best2 = neighbors[best2_idx]

    result = {
        "query_image": str(query_image),
        "stage1_best": str(best1),
        "stage1_score": float(stage1_scores[best1_idx]),
        "stage2_best": str(best2),
        "stage2_fused_score": float(fused[best2_idx]),
        "stage2_candidates": [str(p) for p in neighbors],
        "stage2_chamfer": chamfers.astype(float).tolist(),
        "stage2_clip_similarity": clip_sims.astype(float).tolist(),
        "use_clip": use_clip,
        "clip_weight": clip_weight,
    }
    if output_json_path is not None:
        ensure_dir(output_json_path.parent)
        output_json_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        result["output_json"] = str(output_json_path)
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage node search")
    parser.add_argument(
        "--config",
        default="configs/retrieval/two_stage_sample.yaml",
        help="YAML config path",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = load_yaml(config_path)
    result = run_two_stage_search(cfg=cfg, config_path=config_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _main()
