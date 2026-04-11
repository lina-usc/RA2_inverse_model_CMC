from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _make_eval_dir(base: Path, name: str, theta_true: np.ndarray, theta_mean: np.ndarray, param_names: np.ndarray) -> Path:
    eval_dir = base / name
    eval_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        eval_dir / "eval_test_outputs.npz",
        theta_true=theta_true,
        theta_post_mean=theta_mean,
        param_names=param_names,
        eval_idx=np.arange(theta_true.shape[0], dtype=np.int64),
    )
    return eval_dir


def test_compare_feature_sets_writes_manifest_for_direct_script(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "eval" / "compare_feature_sets.py"

    data_out = tmp_path / "data_out"
    data_out.mkdir()

    param_names = np.array(["tau_e", "p0", "w_fb"], dtype=object)
    roles = np.array(
        [
            "internal_model_parameter",
            "exogenous_drive_quantity",
            "internal_model_parameter",
        ],
        dtype=object,
    )
    np.savez(
        data_out / "param_meta.npz",
        param_names=param_names,
        role=roles,
        prior_low=np.array([0.005, 0.05, 0.1], dtype=np.float32),
        prior_high=np.array([0.05, 2.0, 2.0], dtype=np.float32),
    )

    theta_true = np.array(
        [
            [0.010, 0.20, 0.30],
            [0.012, 0.25, 0.32],
            [0.015, 0.30, 0.35],
            [0.018, 0.35, 0.40],
            [0.020, 0.40, 0.45],
            [0.022, 0.45, 0.50],
            [0.025, 0.50, 0.55],
            [0.028, 0.55, 0.60],
        ],
        dtype=np.float32,
    )
    theta_mean_erp = theta_true + np.array(
        [
            [0.001, 0.010, -0.010],
            [0.001, 0.012, -0.010],
            [0.001, 0.010, -0.012],
            [0.001, 0.008, -0.012],
            [0.001, 0.010, -0.014],
            [0.001, 0.012, -0.014],
            [0.001, 0.010, -0.016],
            [0.001, 0.008, -0.016],
        ],
        dtype=np.float32,
    )
    theta_mean_tfr = theta_true + np.array(
        [
            [-0.001, -0.015, 0.018],
            [-0.001, -0.012, 0.016],
            [-0.001, -0.010, 0.014],
            [-0.001, -0.012, 0.012],
            [-0.001, -0.015, 0.010],
            [-0.001, -0.012, 0.008],
            [-0.001, -0.010, 0.006],
            [-0.001, -0.012, 0.004],
        ],
        dtype=np.float32,
    )
    theta_mean_hyb = theta_true + np.array(
        [
            [0.0005, 0.005, -0.004],
            [0.0005, 0.004, -0.004],
            [0.0005, 0.003, -0.003],
            [0.0005, 0.004, -0.003],
            [0.0005, 0.005, -0.002],
            [0.0005, 0.004, -0.002],
            [0.0005, 0.003, -0.001],
            [0.0005, 0.004, -0.001],
        ],
        dtype=np.float32,
    )

    erp_dir = _make_eval_dir(tmp_path, "eval_erp", theta_true, theta_mean_erp, param_names)
    tfr_dir = _make_eval_dir(tmp_path, "eval_tfr", theta_true, theta_mean_tfr, param_names)
    hyb_dir = _make_eval_dir(tmp_path, "eval_hyb", theta_true, theta_mean_hyb, param_names)
    out_dir = tmp_path / "compare_features"

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data-out",
            str(data_out),
            "--erp-dir",
            str(erp_dir),
            "--tfr-dir",
            str(tfr_dir),
            "--hybrid-dir",
            str(hyb_dir),
            "--split",
            "test",
            "--out-dir",
            str(out_dir),
            "--n-bootstrap",
            "20",
            "--seed",
            "7",
            "--dpi",
            "60",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "[compare_feature_sets] manifest:" in result.stdout

    manifest_path = out_dir / "compare_feature_sets_manifest.json"
    summary_json_path = out_dir / "summary_compare_test.json"
    table_path = out_dir / "recoverability_table_test.csv"
    role_summary_path = out_dir / "recoverability_role_summary_test.csv"

    assert manifest_path.exists()
    assert summary_json_path.exists()
    assert table_path.exists()
    assert role_summary_path.exists()

    manifest = json.loads(manifest_path.read_text())
    assert manifest["kind"] == "compare_feature_sets"
    assert manifest["feature_comparison"]["split"] == "test"
    assert manifest["feature_comparison"]["n_bootstrap"] == 20
    assert manifest["feature_comparison"]["seed"] == 7
    assert manifest["outputs"]["files"]["recoverability_table_test.csv"]["exists"] is True
    assert manifest["outputs"]["files"]["recoverability_role_summary_test.csv"]["exists"] is True
    assert manifest["outputs"]["files"]["summary_compare_test.json"]["exists"] is True
    assert manifest["inputs"]["erp_eval"]["files"]["eval_outputs"]["exists"] is True
    assert manifest["inputs"]["tfr_eval"]["files"]["eval_outputs"]["exists"] is True
    assert manifest["inputs"]["hybrid_eval"]["files"]["eval_outputs"]["exists"] is True
    assert manifest["data"]["files"]["param_meta"]["exists"] is True
