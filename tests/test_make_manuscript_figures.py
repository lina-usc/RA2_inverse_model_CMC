from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eval.make_manuscript_figures import (
    _read_eval_npz,
    _read_metric_summary,
    info_gain_bits,
)


PARAM_NAMES = [
    "tau_e",
    "tau_i",
    "g",
    "p0",
    "stim_amp",
    "w_ei",
    "w_ie",
    "w_ff",
    "w_fb",
]

ROLES = [
    "internal_model_parameter",
    "internal_model_parameter",
    "internal_model_parameter",
    "exogenous_drive_quantity",
    "exogenous_drive_quantity",
    "internal_model_parameter",
    "internal_model_parameter",
    "internal_model_parameter",
    "internal_model_parameter",
]


def _metrics_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "param": PARAM_NAMES,
            "role": ROLES,
            "pearson_mean": [0.8, 0.2, 0.3, 0.1, 0.9, 0.4, 0.25, 0.35, 0.05],
            "spearman_mean": [0.79, 0.19, 0.31, 0.09, 0.88, 0.39, 0.24, 0.34, 0.04],
            "rmse_mean": [0.1] * 9,
            "rmse_norm_mean": [0.2, 0.3, 0.25, 0.4, 0.15, 0.28, 0.26, 0.27, 0.5],
            "mean_post_std": [0.05] * 9,
            "cov50": [0.55] * 9,
            "cov90": [0.91] * 9,
        }
    )


def test_read_metric_summary_falls_back_to_metrics(tmp_path: Path):
    _metrics_df().to_csv(tmp_path / "metrics_test.csv", index=False)

    got = _read_metric_summary(str(tmp_path), "test")

    assert got["summary_scope"].tolist() == [
        "legacy_all_9",
        "internal_only_7",
        "exogenous_only_2",
    ]
    assert got["n_params"].tolist() == [9, 7, 2]

    expected_internal = np.mean([0.8, 0.2, 0.3, 0.4, 0.25, 0.35, 0.05])
    actual_internal = float(
        got.loc[got["summary_scope"] == "internal_only_7", "pearson_mean"].iloc[0]
    )
    assert np.isclose(actual_internal, expected_internal)


def test_read_metric_summary_prefers_existing_summary_csv(tmp_path: Path):
    _metrics_df().to_csv(tmp_path / "metrics_test.csv", index=False)

    summary = pd.DataFrame(
        {
            "summary_scope": ["legacy_all_9", "internal_only_7", "exogenous_only_2"],
            "summary_role": [
                "all_latent_quantities",
                "internal_model_parameter",
                "exogenous_drive_quantity",
            ],
            "n_params": [9, 7, 2],
            "pearson_mean": [123.0, 456.0, 789.0],
            "spearman_mean": [1.0, 2.0, 3.0],
            "rmse_mean": [4.0, 5.0, 6.0],
            "rmse_norm_mean": [7.0, 8.0, 9.0],
            "mean_post_std": [10.0, 11.0, 12.0],
            "cov50": [13.0, 14.0, 15.0],
            "cov90": [16.0, 17.0, 18.0],
        }
    )
    summary.to_csv(tmp_path / "metrics_summary_test.csv", index=False)

    got = _read_metric_summary(str(tmp_path), "test")
    assert got["pearson_mean"].tolist() == [123.0, 456.0, 789.0]


def test_read_eval_npz_accepts_theta_post_aliases(tmp_path: Path):
    eval_dir = tmp_path / "eval_dir"
    eval_dir.mkdir()

    theta_true = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    theta_post_mean = theta_true + 0.01
    theta_post_samples = np.stack([theta_true + 0.02, theta_true + 0.03], axis=1)

    np.savez(
        eval_dir / "eval_test_outputs.npz",
        theta_true=theta_true,
        theta_post_mean=theta_post_mean,
        theta_post_samples=theta_post_samples,
        param_names=np.array([b"tau_e", b"stim_amp"]),
    )

    got = _read_eval_npz(str(eval_dir), "test")

    np.testing.assert_allclose(got["theta_mean"], theta_post_mean)
    np.testing.assert_allclose(got["theta_samples"], theta_post_samples)
    assert [x.decode("utf-8") for x in got["param_names"]] == ["tau_e", "stim_amp"]
    assert str(got["_npz_path"].item()).endswith("eval_test_outputs.npz")


def test_info_gain_bits_labels_saved_prior_reference(tmp_path: Path):
    plots_out = tmp_path / "plots"
    data_out = tmp_path / "data"
    fig_out = tmp_path / "figs"
    eval_dir = plots_out / "eval_hybrid_ens"
    eval_dir.mkdir(parents=True)
    data_out.mkdir()
    fig_out.mkdir()

    theta_true = np.array(
        [
            [0.20, 0.60],
            [0.25, 0.55],
            [0.30, 0.50],
        ],
        dtype=np.float32,
    )
    theta_samples = np.array(
        [
            [[0.18, 0.58], [0.19, 0.61], [0.21, 0.59], [0.20, 0.60]],
            [[0.24, 0.54], [0.26, 0.56], [0.25, 0.57], [0.24, 0.55]],
            [[0.29, 0.49], [0.31, 0.51], [0.30, 0.52], [0.30, 0.50]],
        ],
        dtype=np.float32,
    )

    np.savez(
        eval_dir / "eval_test_outputs.npz",
        theta_true=theta_true,
        theta_samples=theta_samples,
        param_names=np.array([b"tau_e", b"stim_amp"]),
    )

    np.savez(
        data_out / "param_meta.npz",
        param_names=np.array([b"tau_e", b"stim_amp"]),
        role=np.array([b"internal_model_parameter", b"exogenous_drive_quantity"]),
        prior_low=np.array([0.10, 0.10], dtype=np.float32),
        prior_high=np.array([0.50, 1.00], dtype=np.float32),
        prior_dist=np.array([b"trunc_normal", b"trunc_gamma"]),
        prior_family_theta=np.array([b"trunc_normal", b"trunc_gamma"]),
        prior_params=np.array([[0.25, 0.08], [4.0, 0.12]], dtype=np.float32),
    )

    info_gain_bits(str(plots_out), str(data_out), str(fig_out), "test", bins=8)

    out = pd.read_csv(fig_out / "info_gain_bits_test.csv")
    assert out["prior_reference"].tolist() == [
        "proposal_prior_theta",
        "proposal_prior_theta",
    ]
    assert out["prior_reference_note"].str.contains("not an acceptance-replayed effective prior").all()
