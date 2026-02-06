from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.path_planning.grid_path import grid_path, grid_straight_path
from src.servo_pipeline.jacobian_builder import build_jacobian
from src.shared_core.config import load_yaml, resolve_path


def run_batch(cfg: dict[str, Any], config_path: Path) -> dict[str, Any]:
    batch_cfg = cfg.get("batch", {})
    mode = str(batch_cfg.get("mode", "straight"))
    start = tuple(map(int, batch_cfg["start"]))
    goal = tuple(map(int, batch_cfg["goal"]))
    radius = int(batch_cfg.get("radius", 15))

    if mode == "straight":
        path = grid_straight_path(start, goal, radius=radius)
    elif mode == "astar":
        path = grid_path(start, goal, radius=radius)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    max_nodes = batch_cfg.get("max_nodes")
    if max_nodes is not None:
        path = path[: int(max_nodes)]

    jac_cfg_path = resolve_path(config_path, str(batch_cfg["jacobian_config"])).resolve()
    jac_cfg = load_yaml(jac_cfg_path)
    built = []
    for node in path:
        target = f"{node[0]}_{node[1]}_{node[2]}"
        try:
            meta = build_jacobian(
                cfg=jac_cfg,
                config_path=jac_cfg_path,
                target_override=target,
            )
            built.append({"target": target, "ok": True, "jacobian_path": meta["jacobian_path"]})
        except Exception as exc:  # noqa: BLE001
            built.append({"target": target, "ok": False, "error": str(exc)})

    return {
        "mode": mode,
        "start": list(start),
        "goal": list(goal),
        "num_nodes": len(path),
        "results": built,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build Jacobians along a planned path")
    parser.add_argument(
        "--config",
        default="configs/path/sample_batch.yaml",
        help="YAML config path",
    )
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = load_yaml(config_path)
    result = run_batch(cfg=cfg, config_path=config_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _main()

