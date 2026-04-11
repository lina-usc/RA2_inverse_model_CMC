from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from sim.regime_filter import RegimeFilterConfig, acceptance_decision

FS = 250
DUR = 2.0
STIM_ONSET = 0.5
N_CH = 16
N_T = int(FS * DUR)


def _make_cfg(**kwargs) -> RegimeFilterConfig:
    return RegimeFilterConfig(fs=FS, duration=DUR, stim_onset=STIM_ONSET, **kwargs)


def _spatial_pattern() -> np.ndarray:
    pattern = np.linspace(-1.5, 1.5, N_CH, dtype=np.float32)
    pattern -= pattern.mean()
    pattern /= float(np.std(pattern) + 1e-6)
    return pattern


def _add_topographic_bump(
    eeg: np.ndarray,
    start: int,
    stop: int,
    amp: float,
    pattern: np.ndarray | None = None,
) -> None:
    if pattern is None:
        pattern = _spatial_pattern()
    eeg[:, start:stop] += np.asarray(pattern, dtype=np.float32)[:, None] * float(amp)


def test_acceptance_modes_separate_phenomenology_from_pathology():
    stim_idx = int(STIM_ONSET * FS)

    common_mode = np.zeros((N_CH, N_T), dtype=np.float32)
    common_mode[:, stim_idx : stim_idx + 30] += 80.0

    ok_full, reason_full = acceptance_decision(common_mode, _make_cfg(), mode="full")
    ok_num, reason_num = acceptance_decision(common_mode, _make_cfg(), mode="numerical-only")
    ok_off, reason_off = acceptance_decision(common_mode, _make_cfg(), mode="off")

    assert not ok_full
    assert reason_full == "no_evoked_peak"
    assert ok_num and reason_num == "ok"
    assert ok_off and reason_off == "ok"

    too_large = np.full((N_CH, N_T), 2000.0, dtype=np.float32)
    ok_num_large, reason_num_large = acceptance_decision(too_large, _make_cfg(), mode="numerical-only")
    ok_off_large, reason_off_large = acceptance_decision(too_large, _make_cfg(), mode="off")

    assert not ok_num_large
    assert reason_num_large == "too_large"
    assert ok_off_large and reason_off_large == "ok"


def test_generate_and_prepare_record_acceptance_mode(tmp_path: Path):
    h5_path = tmp_path / "synthetic_acceptance_off.h5"
    out_dir = tmp_path / "prepared"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "data.generate_dataset",
            "--n",
            "2",
            "--seed",
            "0",
            "--out",
            str(h5_path),
            "--overwrite",
            "--acceptance-mode",
            "off",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with h5py.File(h5_path, "r") as f:
        assert int(f.attrs["accepted_data_simulator"]) == 0
        assert str(f.attrs["acceptance_mode"]) == "off"
        assert str(f.attrs["simulator_population"]) == "raw_simulator"
        assert int(f.attrs["acceptance_pathology_filter_enabled"]) == 0
        assert int(f.attrs["acceptance_phenomenology_filter_enabled"]) == 0

    manifest = json.loads((Path(str(h5_path) + ".manifest.json")).read_text())
    assert manifest["acceptance_mode"] == "off"
    assert manifest["simulator_population"] == "raw_simulator"
    assert manifest["accepted_data_simulator"] is False

    subprocess.run(
        [
            sys.executable,
            "-m",
            "data.prepare_training_data",
            "--in",
            str(h5_path),
            "--out-dir",
            str(out_dir),
            "--overwrite",
            "--max-n",
            "2",
            "--tfr-method",
            "morlet",
            "--tfr-fmin",
            "4",
            "--tfr-fmax",
            "40",
            "--morlet-n-freqs",
            "12",
            "--morlet-cycles-low",
            "4",
            "--morlet-cycles-high",
            "8",
            "--morlet-decim",
            "1",
            "--morlet-n-jobs",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    param_meta = np.load(out_dir / "param_meta.npz", allow_pickle=True)
    assert param_meta["acceptance_mode"].astype(str)[()] == "off"
    assert param_meta["simulator_population"].astype(str)[()] == "raw_simulator"
    assert int(param_meta["accepted_data_simulator"][()]) == 0
    assert int(param_meta["acceptance_pathology_filter_enabled"][()]) == 0
    assert int(param_meta["acceptance_phenomenology_filter_enabled"][()]) == 0

    tfr_meta = np.load(out_dir / "tfr_meta.npz", allow_pickle=True)
    assert tfr_meta["acceptance_mode"].astype(str)[()] == "off"
    assert tfr_meta["simulator_population"].astype(str)[()] == "raw_simulator"

    prep_log = json.loads((out_dir / "prepare_training_data_log.json").read_text())
    assert prep_log["source_dataset_acceptance"]["acceptance_mode"] == "off"
    assert prep_log["source_dataset_acceptance"]["simulator_population"] == "raw_simulator"
    assert prep_log["source_dataset_acceptance"]["accepted_data_simulator"] is False
    assert prep_log["source_dataset_acceptance"]["regime_filter_config_json"].lstrip().startswith("{")
