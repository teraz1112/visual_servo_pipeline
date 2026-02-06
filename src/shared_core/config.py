from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {file_path}")
    return data


def resolve_path(config_path: str | Path, raw_path: str) -> Path:
    base = Path(config_path).resolve().parent
    p = Path(raw_path)
    return p if p.is_absolute() else (base / p)

