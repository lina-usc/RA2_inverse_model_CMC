from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

DEFAULT_PACKAGE_NAMES = [
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "mne",
    "scikit-learn",
    "tensorflow",
    "keras",
    "h5py",
    "joblib",
]


def _decode_scalar(x: Any) -> Any:
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    if isinstance(x, np.generic):
        return x.item()
    return x


def _decode_array(arr: np.ndarray) -> Any:
    arr = np.asarray(arr)
    if arr.shape == ():
        return _decode_scalar(arr.item())
    out = arr.tolist()
    return _jsonable(out)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _decode_array(x)
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    if isinstance(x, np.generic):
        return _decode_scalar(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    return str(x)


def utc_timestamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def command_record(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    if argv is None:
        argv = sys.argv
    argv_list = [str(x) for x in argv]
    return {
        "argv": argv_list,
        "cli": shlex.join(argv_list),
        "cwd": os.getcwd(),
    }


def package_versions(package_names: Optional[Iterable[str]] = None) -> Dict[str, Optional[str]]:
    names = list(DEFAULT_PACKAGE_NAMES if package_names is None else package_names)
    out: Dict[str, Optional[str]] = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def python_record() -> Dict[str, Any]:
    return {
        "version": sys.version,
        "version_info": {
            "major": sys.version_info.major,
            "minor": sys.version_info.minor,
            "micro": sys.version_info.micro,
        },
        "executable": sys.executable,
        "platform": platform.platform(),
    }


def git_record(repo_root: str) -> Dict[str, Any]:
    repo_root = os.path.abspath(repo_root)
    record: Dict[str, Any] = {
        "repo_root": repo_root,
        "available": False,
        "commit": None,
        "short_commit": None,
        "branch": None,
        "is_dirty": None,
        "status_porcelain": None,
        "error": None,
    }

    def _run(args: Sequence[str]) -> str:
        return subprocess.check_output(["git", "-C", repo_root, *args], stderr=subprocess.STDOUT, text=True).strip()

    try:
        record["commit"] = _run(["rev-parse", "HEAD"])
        record["short_commit"] = _run(["rev-parse", "--short", "HEAD"])
        record["branch"] = _run(["rev-parse", "--abbrev-ref", "HEAD"])
        status = _run(["status", "--short"])
        status_lines = [line for line in status.splitlines() if line.strip()]
        record["status_porcelain"] = status_lines
        record["is_dirty"] = bool(status_lines)
        record["available"] = True
    except Exception as exc:
        record["error"] = str(exc)
    return record


def _sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def file_fingerprint(
    path: str,
    *,
    full_hash_limit_bytes: int = 4 * 1024 * 1024,
    edge_hash_bytes: int = 1024 * 1024,
) -> Dict[str, Any]:
    path_abs = os.path.abspath(path)
    out: Dict[str, Any] = {
        "path": path_abs,
        "exists": os.path.exists(path_abs),
    }
    if not out["exists"]:
        return out

    st = os.stat(path_abs)
    size = int(st.st_size)
    out.update(
        {
            "size_bytes": size,
            "mtime_epoch_sec": float(st.st_mtime),
        }
    )

    try:
        with open(path_abs, "rb") as fh:
            if size <= full_hash_limit_bytes:
                out["hash_mode"] = "sha256_full"
                out["sha256"] = _sha256_bytes(fh.read())
            else:
                n = int(min(edge_hash_bytes, size))
                head = fh.read(n)
                if size > n:
                    fh.seek(max(0, size - n))
                    tail = fh.read(n)
                else:
                    tail = b""
                out["hash_mode"] = "sha256_first_last_bytes"
                out["hash_bytes_per_edge"] = n
                out["sha256"] = _sha256_bytes(head + tail)
    except Exception as exc:
        out["hash_error"] = str(exc)

    if path_abs.endswith(".npy"):
        try:
            arr = np.load(path_abs, mmap_mode="r")
            out["npy_shape"] = [int(x) for x in arr.shape]
            out["npy_dtype"] = str(arr.dtype)
        except Exception as exc:
            out["npy_error"] = str(exc)
    elif path_abs.endswith(".npz"):
        try:
            z = np.load(path_abs, allow_pickle=True)
            out["npz_keys"] = sorted([str(k) for k in z.files])
        except Exception as exc:
            out["npz_error"] = str(exc)

    return out


def load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r") as fh:
        return json.load(fh)


def _npz_subset(path: str, keys: Sequence[str]) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    out: Dict[str, Any] = {}
    with np.load(path, allow_pickle=True) as z:
        for key in keys:
            if key in z.files:
                out[key] = _jsonable(z[key])
    return out


def _json_subset(src: Optional[Mapping[str, Any]], keys: Sequence[str]) -> Dict[str, Any]:
    if src is None:
        return {}
    out: Dict[str, Any] = {}
    for key in keys:
        if key in src:
            out[key] = _jsonable(src[key])
    return out


def _source_dataset_summary(source_h5_path: Optional[str]) -> Dict[str, Any]:
    if not source_h5_path:
        return {}
    source_h5_abs = os.path.abspath(source_h5_path)
    manifest_path = source_h5_abs + ".manifest.json"
    manifest_json = load_json(manifest_path)
    return {
        "path": source_h5_abs,
        "fingerprint": file_fingerprint(source_h5_abs),
        "manifest_path": manifest_path if os.path.exists(manifest_path) else None,
        "manifest": _json_subset(
            manifest_json,
            [
                "acceptance_mode",
                "acceptance_mode_description",
                "accepted_data_simulator",
                "simulator_population",
                "acceptance_pathology_filter_enabled",
                "acceptance_phenomenology_filter_enabled",
                "regime_filter_config",
                "n_requested",
                "n_written",
                "n_attempts_total",
                "accept_rate",
                "reject_counts",
                "seed",
                "leadfield_seed",
            ],
        ),
    }


def collect_prepared_data_metadata(data_out_dir: str, *, feature_file: Optional[str] = None) -> Dict[str, Any]:
    data_out_dir = os.path.abspath(data_out_dir)
    out: Dict[str, Any] = {
        "data_out_dir": data_out_dir,
        "exists": os.path.isdir(data_out_dir),
    }
    if not out["exists"]:
        return out

    param_meta_path = os.path.join(data_out_dir, "param_meta.npz")
    tfr_meta_path = os.path.join(data_out_dir, "tfr_meta.npz")
    erp_meta_path = os.path.join(data_out_dir, "erp_meta.npz")
    params_path = os.path.join(data_out_dir, "params.npy")
    prepare_log_path = os.path.join(data_out_dir, "prepare_training_data_log.json")
    quantity_metadata_path = os.path.join(data_out_dir, "quantity_metadata.json")
    splits_path = os.path.join(data_out_dir, "splits.npz")

    files: Dict[str, Any] = {
        "params": file_fingerprint(params_path),
        "param_meta": file_fingerprint(param_meta_path),
        "tfr_meta": file_fingerprint(tfr_meta_path),
        "erp_meta": file_fingerprint(erp_meta_path),
        "prepare_training_data_log": file_fingerprint(prepare_log_path),
        "quantity_metadata": file_fingerprint(quantity_metadata_path),
        "splits": file_fingerprint(splits_path),
    }
    if feature_file is not None:
        files["selected_feature_file"] = file_fingerprint(feature_file)
    out["files"] = files

    param_meta = _npz_subset(
        param_meta_path,
        [
            "param_names",
            "role",
            "prior_low",
            "prior_high",
            "prior_dist",
            "prior_family_theta",
            "primary_summary_role",
            "legacy_summary_count",
            "primary_summary_count",
            "acceptance_mode",
            "acceptance_mode_description",
            "simulator_population",
            "accepted_data_simulator",
            "acceptance_pathology_filter_enabled",
            "acceptance_phenomenology_filter_enabled",
            "regime_filter_config_json",
        ],
    )
    if param_meta:
        out["param_meta"] = param_meta

    tfr_meta = _npz_subset(
        tfr_meta_path,
        [
            "tfr_backend",
            "tfr_method",
            "f_min",
            "f_max",
            "nperseg",
            "noverlap",
            "nfft",
            "morlet_n_freqs",
            "morlet_n_cycles_low",
            "morlet_n_cycles_high",
            "morlet_decim",
            "morlet_n_jobs",
            "n_time_patches",
            "n_freq_patches",
            "n_tokens_erp",
            "n_tokens_tfr",
            "n_tokens_total",
            "feature_dim",
            "token_order",
            "acceptance_mode",
            "acceptance_mode_description",
            "simulator_population",
            "accepted_data_simulator",
            "acceptance_pathology_filter_enabled",
            "acceptance_phenomenology_filter_enabled",
        ],
    )
    if tfr_meta:
        out["tfr_meta"] = tfr_meta

    prepare_log = load_json(prepare_log_path)
    if prepare_log is not None:
        out["prepare_training_data_log"] = _json_subset(
            prepare_log,
            [
                "in_h5",
                "out_dir",
                "N",
                "channels",
                "params",
                "quantity_roles",
                "source_dataset_acceptance",
            ],
        )

    source_h5 = None
    if prepare_log is not None:
        source_h5 = prepare_log.get("in_h5")
    out["source_dataset"] = _source_dataset_summary(source_h5)
    return out


def collect_model_dir_metadata(model_dir: str) -> Dict[str, Any]:
    model_dir = os.path.abspath(model_dir)
    out: Dict[str, Any] = {
        "model_dir": model_dir,
        "exists": os.path.isdir(model_dir),
    }
    if not out["exists"]:
        return out

    train_manifest_path = os.path.join(model_dir, "train_manifest.json")
    train_config_path = os.path.join(model_dir, "train_config.json")
    model_config_path = os.path.join(model_dir, "model_config.npz")
    history_path = os.path.join(model_dir, "history.json")
    split_indices_path = os.path.join(model_dir, "split_indices_used.npz")
    scaler_stats_path = os.path.join(model_dir, "scaler_stats.npz")

    out["files"] = {
        "train_manifest": file_fingerprint(train_manifest_path),
        "train_config": file_fingerprint(train_config_path),
        "model_config": file_fingerprint(model_config_path),
        "history": file_fingerprint(history_path),
        "split_indices_used": file_fingerprint(split_indices_path),
        "scaler_stats": file_fingerprint(scaler_stats_path),
    }

    train_config = load_json(train_config_path)
    if train_config is not None:
        out["train_config"] = _json_subset(
            train_config,
            [
                "run_name",
                "features",
                "arch",
                "posterior",
                "train_seed",
                "split_seed",
                "epochs",
                "warmup_epochs",
                "batch_size",
                "learning_rate",
                "d_model",
                "num_heads",
                "ff_dim",
                "num_layers",
                "dropout",
                "augment_std",
                "token_drop",
                "channel_drop",
                "n_params",
                "n_tokens",
                "feature_dim",
                "n_tokens_erp",
                "n_tokens_tfr",
                "n_time_patches",
                "n_freq_patches",
                "out_dim",
            ],
        )

    train_manifest = load_json(train_manifest_path)
    if train_manifest is not None:
        out["train_manifest"] = _json_subset(
            train_manifest,
            [
                "kind",
                "timestamp_utc",
                "git",
                "training",
                "data",
                "split",
                "outputs",
            ],
        )

    keras_files = sorted(
        [os.path.join(model_dir, name) for name in os.listdir(model_dir) if name.endswith(".keras")]
    )
    out["checkpoints"] = [file_fingerprint(path) for path in keras_files]
    return out


def collect_eval_dir_metadata(eval_dir: str, split: str) -> Dict[str, Any]:
    eval_dir = os.path.abspath(eval_dir)
    out: Dict[str, Any] = {
        "eval_dir": eval_dir,
        "exists": os.path.isdir(eval_dir),
    }
    if not out["exists"]:
        return out

    eval_manifest_path = os.path.join(eval_dir, "evaluation_manifest.json")
    metrics_path = os.path.join(eval_dir, f"metrics_{split}.csv")
    metrics_summary_path = os.path.join(eval_dir, f"metrics_summary_{split}.csv")
    eval_npz_path = os.path.join(eval_dir, f"eval_{split}_outputs.npz")
    if not os.path.exists(eval_npz_path):
        fallback_npz = os.path.join(eval_dir, "eval_test_outputs.npz")
        if os.path.exists(fallback_npz):
            eval_npz_path = fallback_npz
    nll_hist_path = os.path.join(eval_dir, f"nllz_hist_{split}.png")

    out["files"] = {
        "evaluation_manifest": file_fingerprint(eval_manifest_path),
        "metrics": file_fingerprint(metrics_path),
        "metrics_summary": file_fingerprint(metrics_summary_path),
        "eval_outputs": file_fingerprint(eval_npz_path),
        "nll_hist": file_fingerprint(nll_hist_path),
    }

    eval_manifest = load_json(eval_manifest_path)
    if eval_manifest is not None:
        out["evaluation_manifest"] = _json_subset(
            eval_manifest,
            [
                "kind",
                "timestamp_utc",
                "git",
                "evaluation",
                "data",
                "ensemble",
                "outputs",
            ],
        )

    return out


def build_base_manifest(kind: str, repo_root: str, *, argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    return {
        "manifest_schema_version": 1,
        "kind": str(kind),
        "timestamp_utc": utc_timestamp(),
        "command": command_record(argv),
        "python": python_record(),
        "packages": package_versions(),
        "git": git_record(repo_root),
    }


def write_manifest(path: str, payload: Mapping[str, Any]) -> str:
    path_abs = os.path.abspath(path)
    os.makedirs(os.path.dirname(path_abs), exist_ok=True)
    with open(path_abs, "w") as fh:
        json.dump(_jsonable(dict(payload)), fh, indent=2, sort_keys=False)
    return path_abs
