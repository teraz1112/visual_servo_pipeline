from pathlib import Path

import pytest

from src.retrieval_pipeline.two_stage_search import run_two_stage_search
from src.shared_core.config import load_yaml

pytestmark = pytest.mark.smoke


def test_two_stage_search_smoke(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    cfg_path = root / "configs/retrieval/two_stage_sample.yaml"
    cfg = load_yaml(cfg_path)
    cfg["paths"]["output_json"] = str(tmp_path / "search.json")
    result = run_two_stage_search(cfg=cfg, config_path=cfg_path)
    assert Path(result["stage1_best"]).exists()
    assert Path(result["stage2_best"]).exists()
    assert (tmp_path / "search.json").exists()
