from pathlib import Path

import pytest

from src.servo_pipeline.ibvs_runner import run_ibvs_step
from src.servo_pipeline.jacobian_builder import build_jacobian
from src.shared_core.config import load_yaml

pytestmark = pytest.mark.smoke


def test_jacobian_and_ibvs_smoke(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]

    jac_cfg_path = root / "configs/servo/rabbit_rgb_sample.yaml"
    jac_cfg = load_yaml(jac_cfg_path)
    jac_out = tmp_path / "jacobian"
    jac_cfg["jacobian"]["output_dir"] = str(jac_out)
    meta = build_jacobian(cfg=jac_cfg, config_path=jac_cfg_path)
    assert meta["shape"][0] == 6
    assert Path(meta["jacobian_path"]).exists()

    ibvs_cfg_path = root / "configs/servo/ibvs_step_sample.yaml"
    ibvs_cfg = load_yaml(ibvs_cfg_path)
    ibvs_cfg["paths"]["jacobian_path"] = meta["jacobian_path"]
    ibvs_cfg["paths"]["output_json"] = str(tmp_path / "ibvs.json")
    result = run_ibvs_step(cfg=ibvs_cfg, config_path=ibvs_cfg_path)
    assert len(result["pred_delta"]) == 6
    assert (tmp_path / "ibvs.json").exists()
