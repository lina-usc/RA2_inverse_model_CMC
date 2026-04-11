#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _discover_repo_root() -> Path:
    this_file = Path(__file__).resolve()
    for candidate in [this_file.parent] + list(this_file.parents):
        if (candidate / "utils" / "run_manifest.py").exists():
            return candidate
    return Path.cwd()


_REPO_ROOT = _discover_repo_root()
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils.run_manifest import build_base_manifest, file_fingerprint, load_json, write_manifest


def _find_single(root: Path, patterns: Sequence[str]) -> Optional[Path]:
    matches: List[Path] = []
    for pattern in patterns:
        matches.extend(sorted(root.glob(pattern)))
    uniq = []
    seen = set()
    for path in matches:
        s = str(path.resolve())
        if s not in seen:
            uniq.append(path)
            seen.add(s)
    if not uniq:
        return None
    return sorted(uniq)[0]


def _safe_manifest_subset(manifest: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if manifest is None:
        return None
    keep = [
        "acceptance_mode",
        "acceptance_mode_description",
        "accepted_data_simulator",
        "simulator_population",
        "acceptance_pathology_filter_enabled",
        "acceptance_phenomenology_filter_enabled",
        "n_requested",
        "n_written",
        "n_attempts_total",
        "accept_rate",
        "reject_counts",
        "seed",
        "leadfield_seed",
    ]
    return {k: manifest.get(k) for k in keep if k in manifest}


def _compare_numeric_npy(path_a: Path, path_b: Path, chunk_elems: int = 1_000_000) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "path_a": str(path_a),
        "path_b": str(path_b),
        "fingerprint_a": file_fingerprint(str(path_a)),
        "fingerprint_b": file_fingerprint(str(path_b)),
        "exists_a": path_a.exists(),
        "exists_b": path_b.exists(),
    }
    if not path_a.exists() or not path_b.exists():
        return out

    a = np.load(path_a, mmap_mode="r")
    b = np.load(path_b, mmap_mode="r")
    out["shape_a"] = [int(x) for x in a.shape]
    out["shape_b"] = [int(x) for x in b.shape]
    out["dtype_a"] = str(a.dtype)
    out["dtype_b"] = str(b.dtype)
    out["shape_equal"] = bool(a.shape == b.shape)
    out["dtype_equal"] = bool(a.dtype == b.dtype)

    if a.shape != b.shape:
        return out

    if not np.issubdtype(a.dtype, np.number) or not np.issubdtype(b.dtype, np.number):
        out["array_equal"] = bool(np.array_equal(np.asarray(a), np.asarray(b)))
        return out

    flat_a = a.reshape(-1)
    flat_b = b.reshape(-1)
    n = int(flat_a.size)
    max_abs_diff = 0.0
    sum_abs_diff = 0.0
    all_equal = True

    for start in range(0, n, chunk_elems):
        stop = min(start + chunk_elems, n)
        xa = np.asarray(flat_a[start:stop], dtype=np.float64)
        xb = np.asarray(flat_b[start:stop], dtype=np.float64)
        diff = np.abs(xa - xb)
        block_max = float(np.max(diff)) if diff.size else 0.0
        block_sum = float(np.sum(diff)) if diff.size else 0.0
        if block_max != 0.0:
            all_equal = False
        if block_max > max_abs_diff:
            max_abs_diff = block_max
        sum_abs_diff += block_sum

    out["array_equal"] = bool(all_equal)
    out["n_elements"] = n
    out["max_abs_diff"] = max_abs_diff
    out["mean_abs_diff"] = float(sum_abs_diff / max(1, n))
    return out


def _compare_csv(
    path_a: Path,
    path_b: Path,
    key_priority: Sequence[str],
    label_a: str,
    label_b: str,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    stats: Dict[str, Any] = {
        "path_a": str(path_a),
        "path_b": str(path_b),
        "exists_a": path_a.exists(),
        "exists_b": path_b.exists(),
    }
    if not path_a.exists() or not path_b.exists():
        return None, stats

    a = pd.read_csv(path_a)
    b = pd.read_csv(path_b)

    keys = [c for c in key_priority if c in a.columns and c in b.columns]
    if not keys:
        a = a.copy()
        b = b.copy()
        a["_row"] = np.arange(len(a))
        b["_row"] = np.arange(len(b))
        keys = ["_row"]

    numeric_cols = [
        c
        for c in a.columns
        if c in b.columns
        and c not in keys
        and pd.api.types.is_numeric_dtype(a[c])
        and pd.api.types.is_numeric_dtype(b[c])
    ]

    merged = a[keys + numeric_cols].merge(
        b[keys + numeric_cols],
        on=keys,
        how="outer",
        suffixes=(f"_{label_a}", f"_{label_b}"),
        indicator=True,
    )

    for c in numeric_cols:
        merged[f"delta_{c}"] = merged[f"{c}_{label_b}"] - merged[f"{c}_{label_a}"]

    delta_cols = [c for c in merged.columns if c.startswith("delta_")]
    stats.update(
        {
            "keys": keys,
            "numeric_cols": numeric_cols,
            "n_rows_a": int(len(a)),
            "n_rows_b": int(len(b)),
            "n_rows_merged": int(len(merged)),
            "n_unmatched_rows": int((merged["_merge"] != "both").sum()),
            "delta_cols": delta_cols,
        }
    )
    if delta_cols:
        delta_arr = merged[delta_cols].to_numpy(dtype=float)
        stats["max_abs_delta"] = float(np.nanmax(np.abs(delta_arr)))
        stats["mean_abs_delta"] = float(np.nanmean(np.abs(delta_arr)))
    return merged, stats


def _write_delta_csv(df: Optional[pd.DataFrame], out_path: Path) -> Optional[str]:
    if df is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return str(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-a", required=True)
    ap.add_argument("--root-b", required=True)
    ap.add_argument("--label-a", default="full")
    ap.add_argument("--label-b", default="numonly")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    root_a = Path(args.root_a)
    root_b = Path(args.root_b)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "label_a": args.label_a,
        "label_b": args.label_b,
        "root_a": str(root_a),
        "root_b": str(root_b),
        "split": args.split,
    }

    raw_manifest_a_path = _find_single(root_a, ["raw_*.h5.manifest.json"])
    raw_manifest_b_path = _find_single(root_b, ["raw_*.h5.manifest.json"])
    raw_h5_a_path = _find_single(root_a, ["raw_*.h5"])
    raw_h5_b_path = _find_single(root_b, ["raw_*.h5"])
    raw_manifest_a = load_json(str(raw_manifest_a_path)) if raw_manifest_a_path else None
    raw_manifest_b = load_json(str(raw_manifest_b_path)) if raw_manifest_b_path else None

    summary["raw_dataset_compare"] = {
        "raw_h5_a": file_fingerprint(str(raw_h5_a_path)) if raw_h5_a_path else None,
        "raw_h5_b": file_fingerprint(str(raw_h5_b_path)) if raw_h5_b_path else None,
        "raw_manifest_a_path": str(raw_manifest_a_path) if raw_manifest_a_path else None,
        "raw_manifest_b_path": str(raw_manifest_b_path) if raw_manifest_b_path else None,
        "raw_manifest_a": _safe_manifest_subset(raw_manifest_a),
        "raw_manifest_b": _safe_manifest_subset(raw_manifest_b),
    }

    data_out_a = root_a / "data_out"
    data_out_b = root_b / "data_out"
    array_compare = {}
    for name in ["params.npy", "features.npy", "features_erp.npy", "features_tfr.npy"]:
        array_compare[name] = _compare_numeric_npy(data_out_a / name, data_out_b / name)
        print("ARRAY_COMPARE", name, {
            "array_equal": array_compare[name].get("array_equal"),
            "max_abs_diff": array_compare[name].get("max_abs_diff"),
            "mean_abs_diff": array_compare[name].get("mean_abs_diff"),
        })
    summary["prepared_array_compare"] = array_compare

    compare_dir_a = root_a / "compare_features"
    compare_dir_b = root_b / "compare_features"
    figures_dir_a = root_a / "figures"
    figures_dir_b = root_b / "figures"

    role_df, role_stats = _compare_csv(
        compare_dir_a / f"recoverability_role_summary_{args.split}.csv",
        compare_dir_b / f"recoverability_role_summary_{args.split}.csv",
        ["summary_scope", "summary_role", "n_params"],
        args.label_a,
        args.label_b,
    )
    role_out = _write_delta_csv(role_df, out_dir / f"role_summary_delta_{args.split}.csv")

    ablation_df, ablation_stats = _compare_csv(
        figures_dir_a / f"ablation_summary_{args.split}.csv",
        figures_dir_b / f"ablation_summary_{args.split}.csv",
        ["setting", "summary_scope", "summary_role", "n_params"],
        args.label_a,
        args.label_b,
    )
    ablation_out = _write_delta_csv(ablation_df, out_dir / f"ablation_delta_{args.split}.csv")

    info_gain_df, info_gain_stats = _compare_csv(
        figures_dir_a / f"info_gain_bits_{args.split}.csv",
        figures_dir_b / f"info_gain_bits_{args.split}.csv",
        ["param"],
        args.label_a,
        args.label_b,
    )
    info_gain_out = _write_delta_csv(info_gain_df, out_dir / f"info_gain_delta_{args.split}.csv")

    summary["top_level_table_compare"] = {
        "role_summary": {"stats": role_stats, "out_csv": role_out},
        "ablation_summary": {"stats": ablation_stats, "out_csv": ablation_out},
        "info_gain": {"stats": info_gain_stats, "out_csv": info_gain_out},
    }

    plots_a = root_a / "plots_out"
    plots_b = root_b / "plots_out"
    eval_names_a = {p.name for p in plots_a.iterdir() if p.is_dir() and p.name.startswith("eval_")} if plots_a.exists() else set()
    eval_names_b = {p.name for p in plots_b.iterdir() if p.is_dir() and p.name.startswith("eval_")} if plots_b.exists() else set()
    common_eval_names = sorted(eval_names_a.intersection(eval_names_b))

    eval_compare: Dict[str, Any] = {}
    for eval_name in common_eval_names:
        eval_dir_a = plots_a / eval_name
        eval_dir_b = plots_b / eval_name

        metrics_df, metrics_stats = _compare_csv(
            eval_dir_a / f"metrics_{args.split}.csv",
            eval_dir_b / f"metrics_{args.split}.csv",
            ["param", "role"],
            args.label_a,
            args.label_b,
        )
        metrics_summary_df, metrics_summary_stats = _compare_csv(
            eval_dir_a / f"metrics_summary_{args.split}.csv",
            eval_dir_b / f"metrics_summary_{args.split}.csv",
            ["summary_scope", "summary_role", "n_params"],
            args.label_a,
            args.label_b,
        )

        metrics_out = _write_delta_csv(metrics_df, out_dir / "eval_deltas" / f"{eval_name}_metrics_delta_{args.split}.csv")
        metrics_summary_out = _write_delta_csv(
            metrics_summary_df,
            out_dir / "eval_deltas" / f"{eval_name}_metrics_summary_delta_{args.split}.csv",
        )

        eval_compare[eval_name] = {
            "metrics": {"stats": metrics_stats, "out_csv": metrics_out},
            "metrics_summary": {"stats": metrics_summary_stats, "out_csv": metrics_summary_out},
        }

        print("EVAL_COMPARE", eval_name, {
            "metrics_max_abs_delta": metrics_stats.get("max_abs_delta"),
            "metrics_summary_max_abs_delta": metrics_summary_stats.get("max_abs_delta"),
        })

    summary["eval_compare"] = eval_compare

    summary_path = write_manifest(str(out_dir / "comparison_summary.json"), summary)

    compare_manifest = build_base_manifest("acceptance_mode_smoke_comparison", str(_REPO_ROOT))
    compare_manifest["comparison"] = summary
    manifest_path = write_manifest(str(out_dir / "comparison_manifest.json"), compare_manifest)

    print("Wrote", summary_path)
    print("Wrote", manifest_path)


if __name__ == "__main__":
    main()
