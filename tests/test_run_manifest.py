from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from utils.run_manifest import (
    build_base_manifest,
    collect_eval_dir_metadata,
    collect_model_dir_metadata,
    collect_prepared_data_metadata,
    file_fingerprint,
    write_manifest,
)


def _write_prepared_data_dir(root: Path) -> None:
    np.save(root / "params.npy", np.zeros((3, 2), dtype=np.float32))
    np.save(root / "features.npy", np.zeros((3, 4, 2), dtype=np.float32))
    np.savez(
        root / "param_meta.npz",
        param_names=np.array([b"tau_e", b"stim_amp"]),
        role=np.array([b"internal_model_parameter", b"exogenous_drive_quantity"]),
        prior_low=np.array([0.1, 0.2], dtype=np.float32),
        prior_high=np.array([0.5, 1.0], dtype=np.float32),
        prior_dist=np.array([b"trunc_gamma", b"trunc_gamma"]),
        prior_family_theta=np.array([b"trunc_gamma", b"trunc_gamma"]),
        primary_summary_role=np.array("internal_model_parameter", dtype="S"),
        legacy_summary_count=np.array(2, dtype=np.int32),
        primary_summary_count=np.array(1, dtype=np.int32),
        acceptance_mode=np.array("numerical-only", dtype="S"),
        acceptance_mode_description=np.array("pathology filtered", dtype="S"),
        simulator_population=np.array("pathology_filtered_simulator", dtype="S"),
        accepted_data_simulator=np.array(0, dtype=np.int32),
        acceptance_pathology_filter_enabled=np.array(1, dtype=np.int32),
        acceptance_phenomenology_filter_enabled=np.array(0, dtype=np.int32),
        regime_filter_config_json=np.array('{"fs": 250}', dtype="S"),
    )
    np.savez(
        root / "tfr_meta.npz",
        tfr_backend=np.array("morlet", dtype="S"),
        tfr_method=np.array("Morlet_power_db_ratio_pre_stim", dtype="S"),
        f_min=np.array(4.0, dtype=np.float32),
        f_max=np.array(40.0, dtype=np.float32),
        morlet_n_freqs=np.array(48, dtype=np.int32),
        morlet_n_cycles_low=np.array(4.0, dtype=np.float32),
        morlet_n_cycles_high=np.array(8.0, dtype=np.float32),
        morlet_decim=np.array(1, dtype=np.int32),
        morlet_n_jobs=np.array(1, dtype=np.int32),
        n_time_patches=np.array(25, dtype=np.int32),
        n_freq_patches=np.array(15, dtype=np.int32),
        n_tokens_erp=np.array(25, dtype=np.int32),
        n_tokens_tfr=np.array(375, dtype=np.int32),
        n_tokens_total=np.array(400, dtype=np.int32),
        feature_dim=np.array(16, dtype=np.int32),
        token_order=np.array("ERP_then_TFR_time_major_freq_minor", dtype="S"),
        acceptance_mode=np.array("numerical-only", dtype="S"),
        acceptance_mode_description=np.array("pathology filtered", dtype="S"),
        simulator_population=np.array("pathology_filtered_simulator", dtype="S"),
        accepted_data_simulator=np.array(0, dtype=np.int32),
        acceptance_pathology_filter_enabled=np.array(1, dtype=np.int32),
        acceptance_phenomenology_filter_enabled=np.array(0, dtype=np.int32),
    )
    (root / "quantity_metadata.json").write_text(json.dumps([{"name": "tau_e"}, {"name": "stim_amp"}], indent=2))
    source_h5 = root / "raw_source.h5"
    source_h5.write_bytes(b"fake-h5")
    (root / "raw_source.h5.manifest.json").write_text(
        json.dumps(
            {
                "acceptance_mode": "numerical-only",
                "accepted_data_simulator": False,
                "simulator_population": "pathology_filtered_simulator",
                "n_attempts_total": 12,
                "n_written": 10,
                "accept_rate": 10.0 / 12.0,
                "reject_counts": {"ok": 10, "too_large": 2},
            },
            indent=2,
        )
    )
    (root / "prepare_training_data_log.json").write_text(
        json.dumps(
            {
                "in_h5": str(source_h5),
                "out_dir": str(root),
                "N": 3,
                "channels": ["Cz", "Pz"],
                "params": ["tau_e", "stim_amp"],
                "quantity_roles": {
                    "tau_e": "internal_model_parameter",
                    "stim_amp": "exogenous_drive_quantity",
                },
                "source_dataset_acceptance": {
                    "acceptance_mode": "numerical-only",
                    "simulator_population": "pathology_filtered_simulator",
                    "accepted_data_simulator": False,
                },
            },
            indent=2,
        )
    )


def test_file_fingerprint_small_file_uses_full_sha256(tmp_path: Path):
    path = tmp_path / "small.txt"
    path.write_text("abc")
    fp = file_fingerprint(str(path))
    assert fp["exists"] is True
    assert fp["hash_mode"] == "sha256_full"
    assert fp["size_bytes"] == 3


def test_collect_prepared_data_metadata_reads_acceptance_and_source_manifest(tmp_path: Path):
    _write_prepared_data_dir(tmp_path)
    meta = collect_prepared_data_metadata(str(tmp_path), feature_file=str(tmp_path / "features.npy"))

    assert meta["param_meta"]["acceptance_mode"] == "numerical-only"
    assert meta["tfr_meta"]["tfr_backend"] == "morlet"
    assert meta["prepare_training_data_log"]["source_dataset_acceptance"]["simulator_population"] == "pathology_filtered_simulator"
    assert meta["source_dataset"]["manifest"]["n_attempts_total"] == 12
    assert meta["files"]["selected_feature_file"]["npy_shape"] == [3, 4, 2]


def test_collect_model_and_eval_dir_metadata_pick_up_existing_manifests(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "paramtoken_best.keras").write_bytes(b"best")
    (model_dir / "paramtoken_final.keras").write_bytes(b"final")
    (model_dir / "history.json").write_text(json.dumps({"main": {"loss": [1.0]}}))
    (model_dir / "train_config.json").write_text(
        json.dumps(
            {
                "run_name": "smoke",
                "features": "hybrid",
                "arch": "paramtoken",
                "posterior": "diag",
                "train_seed": 2,
                "split_seed": 42,
            },
            indent=2,
        )
    )
    write_manifest(
        model_dir / "train_manifest.json",
        {
            "kind": "training_run",
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "git": {"commit": "abc123"},
            "training": {"train_seed": 2},
            "data": {"param_meta": {"acceptance_mode": "full"}},
            "split": {"split_seed": 42},
            "outputs": {"run_dir": str(model_dir)},
        },
    )

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "metrics_test.csv").write_text("param,pearson_mean\ntau_e,0.5\n")
    (eval_dir / "metrics_summary_test.csv").write_text("summary_scope,summary_role,n_params\nlegacy_all_9,all_latent_quantities,9\n")
    np.savez(eval_dir / "eval_test_outputs.npz", theta_true=np.zeros((1, 2), dtype=np.float32), param_names=np.array([b"tau_e", b"stim_amp"]))
    (eval_dir / "nllz_hist_test.png").write_bytes(b"png")
    write_manifest(
        eval_dir / "evaluation_manifest.json",
        {
            "kind": "evaluation_run",
            "timestamp_utc": "2026-01-02T00:00:00Z",
            "evaluation": {"split": "test"},
            "outputs": {"out_dir": str(eval_dir)},
        },
    )

    model_meta = collect_model_dir_metadata(str(model_dir))
    eval_meta = collect_eval_dir_metadata(str(eval_dir), "test")

    assert model_meta["train_config"]["train_seed"] == 2
    assert model_meta["train_manifest"]["data"]["param_meta"]["acceptance_mode"] == "full"
    assert len(model_meta["checkpoints"]) == 2
    assert eval_meta["files"]["eval_outputs"]["exists"] is True
    assert eval_meta["evaluation_manifest"]["evaluation"]["split"] == "test"


def test_build_base_manifest_and_write_manifest_are_json_serializable(tmp_path: Path):
    manifest = build_base_manifest("unit_test", str(tmp_path), argv=["python", "-m", "demo", "--x", "1"])
    manifest["extra"] = {"arr": np.array([1, 2, 3], dtype=np.int32)}
    out_path = write_manifest(tmp_path / "manifest.json", manifest)

    saved = json.loads(Path(out_path).read_text())
    assert saved["kind"] == "unit_test"
    assert saved["command"]["argv"] == ["python", "-m", "demo", "--x", "1"]
    assert saved["extra"]["arr"] == [1, 2, 3]
