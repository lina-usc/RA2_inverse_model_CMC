"""Generate manuscript figures and summary tables from saved evaluation outputs.

This script consolidates representation comparisons, architecture deltas,
calibration diagnostics, posterior predictive checks, and information-gain
summaries in one place.

Expected directory layout (matches the Morlet evaluation pipeline):
  PLOTS_OUT/
    eval_erp_ens/
      metrics_test.csv
      metrics_summary_test.csv        # optional but preferred
      eval_test_outputs.npz
    eval_tfr_ens/
    eval_hybrid_ens/
    eval_erp_bilstm_ens/
    eval_tfr_bilstm_ens/
    eval_hybrid_bilstm_ens/
    eval_hybrid_diag_ens/
    eval_hybrid_noparamtoken_ens/

Outputs (written to FIG_OUT):
  recoverability_pearson_heatmap_<split>.png
  recoverability_rmse_norm_heatmap_<split>.png
  hybrid_gain_over_best_single_<split>.png
  delta_pearson_heatmap_<split>.png
  delta_rmse_norm_heatmap_<split>.png
  delta_pearson_hybrid_bar_<split>.png
  scatter_true_vs_postmean.png
  residual_hist.png
  coverage_curves.png
  sbc_rank_hist.png
  nllz_hist_<split>.png
  info_gain_bits_<split>.csv
  info_gain_bits_<split>.png
  compare_feature_sets_summary_<split>.csv
  compare_feature_sets_role_summary_<split>.csv
  delta_metrics_<split>.csv
  ablation_summary_<split>.csv (if ablation eval dirs exist)
  ablation_mean_pearson_<split>.png (if ablation eval dirs exist)

Optional (if --run-ppc and --run-sweeps):
  ppc_*.png
  sweep_*_mean_metrics.png

Run example:
  python -m eval.make_manuscript_figures \
    --data-out data_out_morlet \
    --plots-out plots_morlet \
    --fig-out figures_morlet \
    --split test
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.special import erf, gammainc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.run_manifest import (
    build_base_manifest,
    collect_eval_dir_metadata,
    collect_prepared_data_metadata,
    file_fingerprint,
    write_manifest,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_NUMERIC_COLS = [
    "pearson_mean",
    "spearman_mean",
    "rmse_mean",
    "rmse_norm_mean",
    "mean_post_std",
    "cov50",
    "cov90",
]
SUMMARY_SCOPE_ORDER = ["legacy_all_9", "internal_only_7", "exogenous_only_2"]
SUMMARY_ROLE_LABELS = {
    "legacy_all_9": "all_latent_quantities",
    "internal_only_7": "internal_model_parameter",
    "exogenous_only_2": "exogenous_drive_quantity",
}


def _decode(x) -> str:
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    return str(x)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _safe_nanmean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if x.size == 0 or np.all(~np.isfinite(x)):
        return float("nan")
    return float(np.nanmean(x))


def _clean_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "param" in out.columns:
        keep = out["param"].notna()
        param = out.loc[keep, "param"].astype(str)
        keep.loc[keep] = ~param.isin({"", "nan", "None", "MEAN", "SUMMARY"})
        if "summary_scope" in out.columns:
            keep &= out["summary_scope"].isna()
        out = out.loc[keep].copy()
    return out


def _summarize_metrics_df(metrics: pd.DataFrame) -> pd.DataFrame:
    if "param" not in metrics.columns:
        metrics = metrics.reset_index()
    metrics = _clean_metrics_df(metrics)

    rows: List[Dict[str, float]] = []

    def add_row(scope: str, role_label: str, mask: np.ndarray) -> None:
        mask = np.asarray(mask, dtype=bool)
        if mask.size != len(metrics) or not np.any(mask):
            return
        sub = metrics.loc[mask]
        row: Dict[str, float] = {
            "summary_scope": scope,
            "summary_role": role_label,
            "n_params": int(len(sub)),
        }
        for col in SUMMARY_NUMERIC_COLS:
            if col not in sub.columns:
                row[col] = float("nan")
                continue
            vals = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
            if col in {"pearson_mean", "spearman_mean"}:
                row[col] = _safe_nanmean(vals)
            else:
                row[col] = float(np.mean(vals)) if vals.size else float("nan")
        rows.append(row)

    add_row(
        "legacy_all_9",
        SUMMARY_ROLE_LABELS["legacy_all_9"],
        np.ones(len(metrics), dtype=bool),
    )

    if "role" in metrics.columns:
        role = metrics["role"].astype(str)
        add_row(
            "internal_only_7",
            SUMMARY_ROLE_LABELS["internal_only_7"],
            role.eq("internal_model_parameter").to_numpy(),
        )
        add_row(
            "exogenous_only_2",
            SUMMARY_ROLE_LABELS["exogenous_only_2"],
            role.eq("exogenous_drive_quantity").to_numpy(),
        )

    out = pd.DataFrame(rows)
    for col in SUMMARY_NUMERIC_COLS:
        if col not in out.columns:
            out[col] = np.nan
    if not out.empty:
        out["n_params"] = out["n_params"].astype(int)
    return out[
        ["summary_scope", "summary_role", "n_params", *SUMMARY_NUMERIC_COLS]
    ]


def _read_metrics(dir_path: str, split: str) -> pd.DataFrame:
    csv_path = os.path.join(dir_path, f"metrics_{split}.csv")
    df = pd.read_csv(csv_path)
    df = _clean_metrics_df(df)
    if "param" not in df.columns:
        raise ValueError(f"{csv_path} does not contain a param column")
    if df.empty:
        raise ValueError(f"{csv_path} contains no per-parameter metric rows")
    if df["param"].duplicated().any():
        dups = df.loc[df["param"].duplicated(), "param"].astype(str).tolist()
        raise ValueError(f"Duplicate parameter names in {csv_path}: {dups}")
    return df.set_index("param")


def _read_metric_summary(dir_path: str, split: str) -> pd.DataFrame:
    summary_path = os.path.join(dir_path, f"metrics_summary_{split}.csv")
    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)
        needed = {"summary_scope", "summary_role", "n_params"}
        if needed.issubset(df.columns):
            df = df[df["summary_scope"].notna()].copy()
            if not df.empty:
                for col in SUMMARY_NUMERIC_COLS:
                    if col not in df.columns:
                        df[col] = np.nan
                df["summary_scope"] = df["summary_scope"].astype(str)
                df["summary_role"] = df["summary_role"].astype(str)
                df["n_params"] = pd.to_numeric(df["n_params"], errors="coerce").fillna(0).astype(int)
                return df[
                    ["summary_scope", "summary_role", "n_params", *SUMMARY_NUMERIC_COLS]
                ]

    return _summarize_metrics_df(_read_metrics(dir_path, split).reset_index())


def _read_eval_npz(dir_path: str, split: str) -> Dict[str, np.ndarray]:
    candidates = [
        os.path.join(dir_path, f"eval_{split}_outputs.npz"),
        os.path.join(dir_path, "eval_test_outputs.npz"),
    ]
    npz_path = None
    for cand in candidates:
        if os.path.exists(cand):
            npz_path = cand
            break
    if npz_path is None:
        raise FileNotFoundError(f"Could not find evaluation npz in {dir_path}")

    with np.load(npz_path, allow_pickle=True) as d:
        out = {k: d[k] for k in d.files}

    if "theta_mean" not in out and "theta_post_mean" in out:
        out["theta_mean"] = out["theta_post_mean"]
    if "theta_samples" not in out and "theta_post_samples" in out:
        out["theta_samples"] = out["theta_post_samples"]
    if "param_names" in out:
        out["param_names"] = np.asarray(out["param_names"])
    elif "param_names_bytes" in out:
        out["param_names"] = np.asarray(out["param_names_bytes"])
    else:
        raise KeyError(f"param_names missing from {npz_path}")
    out["_npz_path"] = np.array(npz_path, dtype=object)
    return out


def _set_paper_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
        }
    )


def _heatmap(
    mat: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    out_png: str,
    *,
    vmin=None,
    vmax=None,
    cmap=None,
    fmt: str = ".2f",
) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    im = ax.imshow(mat, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=0)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(title)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt = "nan" if not np.isfinite(val) else format(val, fmt)
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close()


def _barplot(values: np.ndarray, labels: List[str], title: str, ylabel: str, out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close()


def make_recoverability_figures(plots_out: str, fig_out: str, split: str) -> None:
    dirs = {
        "ERP": os.path.join(plots_out, "eval_erp_ens"),
        "TFR": os.path.join(plots_out, "eval_tfr_ens"),
        "Hybrid": os.path.join(plots_out, "eval_hybrid_ens"),
    }

    dfs = {k: _read_metrics(v, split) for k, v in dirs.items()}
    summaries = {k: _read_metric_summary(v, split) for k, v in dirs.items()}

    param_names = list(dfs["Hybrid"].index)
    for feat in ["ERP", "TFR", "Hybrid"]:
        if list(dfs[feat].index) != param_names:
            raise ValueError(f"Parameter order mismatch in {feat} metrics")

    if "role" in dfs["Hybrid"].columns:
        roles = dfs["Hybrid"].loc[param_names, "role"].astype(str).tolist()
        for feat in ["ERP", "TFR"]:
            if "role" in dfs[feat].columns:
                feat_roles = dfs[feat].loc[param_names, "role"].astype(str).tolist()
                if feat_roles != roles:
                    raise ValueError(f"Role mismatch between Hybrid and {feat} metrics")
    else:
        roles = ["unknown"] * len(param_names)

    pearson = np.stack([dfs[k].loc[param_names, "pearson_mean"].to_numpy(dtype=float) for k in ["ERP", "TFR", "Hybrid"]], axis=1)
    rmse_norm = np.stack([dfs[k].loc[param_names, "rmse_norm_mean"].to_numpy(dtype=float) for k in ["ERP", "TFR", "Hybrid"]], axis=1)

    _heatmap(
        pearson,
        param_names,
        ["ERP", "TFR", "Hybrid"],
        title=f"Recoverability (Pearson r) — {split}",
        out_png=os.path.join(fig_out, f"recoverability_pearson_heatmap_{split}.png"),
        vmin=-1.0,
        vmax=1.0,
        cmap="coolwarm",
    )

    _heatmap(
        rmse_norm,
        param_names,
        ["ERP", "TFR", "Hybrid"],
        title=f"Recoverability (Normalized RMSE) — {split}",
        out_png=os.path.join(fig_out, f"recoverability_rmse_norm_heatmap_{split}.png"),
        vmin=0.0,
        vmax=float(np.nanpercentile(rmse_norm, 95)),
        cmap="viridis",
        fmt=".3f",
    )

    best_single = np.maximum(pearson[:, 0], pearson[:, 1])
    gain = pearson[:, 2] - best_single
    _barplot(
        gain,
        param_names,
        title=f"Hybrid gain over best single modality (Pearson r) — {split}",
        ylabel="Δ Pearson r",
        out_png=os.path.join(fig_out, f"hybrid_gain_over_best_single_{split}.png"),
    )

    out_rows: List[Dict[str, float]] = []
    for i, p in enumerate(param_names):
        row: Dict[str, float] = {"param": p, "role": roles[i]}
        for feat in ["ERP", "TFR", "Hybrid"]:
            row[f"pearson_{feat.lower()}"] = float(dfs[feat].loc[p, "pearson_mean"])
            if "spearman_mean" in dfs[feat].columns:
                row[f"spearman_{feat.lower()}"] = float(dfs[feat].loc[p, "spearman_mean"])
            if "rmse_mean" in dfs[feat].columns:
                row[f"rmse_{feat.lower()}"] = float(dfs[feat].loc[p, "rmse_mean"])
            row[f"rmse_norm_{feat.lower()}"] = float(dfs[feat].loc[p, "rmse_norm_mean"])
            if "mean_post_std" in dfs[feat].columns:
                row[f"mean_post_std_{feat.lower()}"] = float(dfs[feat].loc[p, "mean_post_std"])
            if "cov50" in dfs[feat].columns:
                row[f"cov50_{feat.lower()}"] = float(dfs[feat].loc[p, "cov50"])
            if "cov90" in dfs[feat].columns:
                row[f"cov90_{feat.lower()}"] = float(dfs[feat].loc[p, "cov90"])
        row["hybrid_gain_over_best_single"] = float(gain[i])
        out_rows.append(row)

    pd.DataFrame(out_rows).to_csv(
        os.path.join(fig_out, f"compare_feature_sets_summary_{split}.csv"),
        index=False,
    )

    role_masks = {
        "legacy_all_9": np.ones(len(param_names), dtype=bool),
        "internal_only_7": np.array([r == "internal_model_parameter" for r in roles], dtype=bool),
        "exogenous_only_2": np.array([r == "exogenous_drive_quantity" for r in roles], dtype=bool),
    }

    role_rows: List[Dict[str, float]] = []
    for scope in SUMMARY_SCOPE_ORDER:
        mask = role_masks[scope]
        if not np.any(mask):
            continue
        row: Dict[str, float] = {
            "summary_scope": scope,
            "summary_role": SUMMARY_ROLE_LABELS[scope],
            "n_params": int(mask.sum()),
            "hybrid_gain_over_best_single_mean": _safe_nanmean(gain[mask]),
        }
        for feat in ["ERP", "TFR", "Hybrid"]:
            feat_summary = summaries[feat]
            feat_row = feat_summary.loc[feat_summary["summary_scope"] == scope]
            if feat_row.empty:
                continue
            feat_row = feat_row.iloc[0]
            for col in SUMMARY_NUMERIC_COLS:
                row[f"{col}_{feat.lower()}"] = float(feat_row[col]) if pd.notna(feat_row[col]) else float("nan")
        role_rows.append(row)

    pd.DataFrame(role_rows).to_csv(
        os.path.join(fig_out, f"compare_feature_sets_role_summary_{split}.csv"),
        index=False,
    )


def make_architecture_compare_figures(plots_out: str, fig_out: str, split: str) -> None:
    pairs = {
        "ERP": (os.path.join(plots_out, "eval_erp_ens"), os.path.join(plots_out, "eval_erp_bilstm_ens")),
        "TFR": (os.path.join(plots_out, "eval_tfr_ens"), os.path.join(plots_out, "eval_tfr_bilstm_ens")),
        "Hybrid": (os.path.join(plots_out, "eval_hybrid_ens"), os.path.join(plots_out, "eval_hybrid_bilstm_ens")),
    }

    tr_hybrid = _read_metrics(pairs["Hybrid"][0], split)
    param_names = list(tr_hybrid.index)
    roles = tr_hybrid["role"].astype(str).tolist() if "role" in tr_hybrid.columns else ["unknown"] * len(param_names)

    d_pearson_cols = []
    d_rmse_cols = []

    for feat in ["ERP", "TFR", "Hybrid"]:
        tr = _read_metrics(pairs[feat][0], split).loc[param_names]
        bl = _read_metrics(pairs[feat][1], split).loc[param_names]

        d_pearson_cols.append((tr["pearson_mean"] - bl["pearson_mean"]).to_numpy(dtype=float))
        d_rmse_cols.append((tr["rmse_norm_mean"] - bl["rmse_norm_mean"]).to_numpy(dtype=float))

    d_pearson = np.stack(d_pearson_cols, axis=1)
    d_rmse = np.stack(d_rmse_cols, axis=1)

    _heatmap(
        d_pearson,
        param_names,
        ["ERP", "TFR", "Hybrid"],
        title=f"Transformer − BiLSTM (Pearson r) — {split}",
        out_png=os.path.join(fig_out, f"delta_pearson_heatmap_{split}.png"),
        vmin=-1.0,
        vmax=1.0,
        cmap="coolwarm",
    )

    lim = float(np.nanpercentile(np.abs(d_rmse), 95))
    _heatmap(
        d_rmse,
        param_names,
        ["ERP", "TFR", "Hybrid"],
        title=f"Transformer − BiLSTM (Normalized RMSE) — {split}",
        out_png=os.path.join(fig_out, f"delta_rmse_norm_heatmap_{split}.png"),
        vmin=-lim,
        vmax=lim,
        cmap="coolwarm",
        fmt=".3f",
    )

    _barplot(
        d_pearson[:, 2],
        param_names,
        title=f"Hybrid: Transformer − BiLSTM (Pearson r) — {split}",
        ylabel="Δ Pearson r",
        out_png=os.path.join(fig_out, f"delta_pearson_hybrid_bar_{split}.png"),
    )

    delta_df = pd.DataFrame(
        {
            "param": param_names,
            "role": roles,
            "d_pearson_erp": d_pearson[:, 0],
            "d_pearson_tfr": d_pearson[:, 1],
            "d_pearson_hybrid": d_pearson[:, 2],
            "d_rmse_norm_erp": d_rmse[:, 0],
            "d_rmse_norm_tfr": d_rmse[:, 1],
            "d_rmse_norm_hybrid": d_rmse[:, 2],
        }
    )
    delta_df.to_csv(os.path.join(fig_out, f"delta_metrics_{split}.csv"), index=False)


def make_scatter_and_residual_figures(plots_out: str, fig_out: str, split: str) -> None:
    d = _read_eval_npz(os.path.join(plots_out, "eval_hybrid_ens"), split)

    param_names = [_decode(x) for x in d["param_names"]]
    theta_true = d["theta_true"].astype(float)
    theta_mean = d["theta_mean"].astype(float)

    P = theta_true.shape[1]
    ncols = 3
    nrows = int(np.ceil(P / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12.0, 10.5))
    axes = np.asarray(axes).reshape(-1)

    for i in range(P):
        ax = axes[i]
        ax.scatter(theta_true[:, i], theta_mean[:, i], s=6, alpha=0.5)
        lo = min(theta_true[:, i].min(), theta_mean[:, i].min())
        hi = max(theta_true[:, i].max(), theta_mean[:, i].max())
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
        ax.set_title(param_names[i])
        ax.set_xlabel("true")
        ax.set_ylabel("posterior mean")
        ax.grid(True, alpha=0.2)

    for j in range(P, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_out, "scatter_true_vs_postmean.png"), dpi=250)
    plt.close()

    resid = theta_mean - theta_true

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12.0, 10.5))
    axes = np.asarray(axes).reshape(-1)

    for i in range(P):
        ax = axes[i]
        ax.hist(resid[:, i], bins=35, alpha=0.85)
        ax.axvline(0.0, linestyle="--", linewidth=1)
        ax.set_title(param_names[i])
        ax.set_xlabel("residual (mean − true)")
        ax.set_ylabel("count")
        ax.grid(True, alpha=0.2)

    for j in range(P, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_out, "residual_hist.png"), dpi=250)
    plt.close()


def make_coverage_curve(plots_out: str, fig_out: str, split: str) -> None:
    d = _read_eval_npz(os.path.join(plots_out, "eval_hybrid_ens"), split)

    theta_true = d["theta_true"].astype(float)
    theta_samps = d["theta_samples"].astype(float)

    P = theta_true.shape[1]
    levels = np.linspace(0.05, 0.95, 19)
    cover = np.zeros((P, len(levels)), dtype=float)

    for li, mass in enumerate(levels):
        lo_q = (1.0 - mass) / 2.0
        hi_q = 1.0 - lo_q
        lo = np.quantile(theta_samps, lo_q, axis=1)
        hi = np.quantile(theta_samps, hi_q, axis=1)
        inside = (theta_true >= lo) & (theta_true <= hi)
        cover[:, li] = inside.mean(axis=0)

    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for i in range(P):
        ax.plot(levels, cover[i], linewidth=1, alpha=0.5)

    ax.plot(levels, cover.mean(axis=0), linewidth=2, label="mean")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="ideal")

    ax.set_xlabel("nominal credible mass")
    ax.set_ylabel("empirical coverage")
    ax.set_title("Coverage curve (Hybrid ensemble)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(fig_out, "coverage_curves.png"), dpi=250)
    plt.close()


def make_sbc_rank_hist(plots_out: str, fig_out: str, split: str, *, bins: int = 10) -> None:
    d = _read_eval_npz(os.path.join(plots_out, "eval_hybrid_ens"), split)

    param_names = [_decode(x) for x in d["param_names"]]
    theta_true = d["theta_true"].astype(float)
    theta_samps = d["theta_samples"].astype(float)

    N, S, P = theta_samps.shape
    ranks = np.zeros((N, P), dtype=int)
    rng = np.random.default_rng(0)

    for i in range(P):
        eps = rng.uniform(-1e-9, 1e-9, size=(N, S))
        samp = theta_samps[:, :, i] + eps
        t = theta_true[:, i]
        ranks[:, i] = np.sum(samp < t[:, None], axis=1)

    np.savez(
        os.path.join(fig_out, f"sbc_ranks_{split}.npz"),
        ranks=ranks,
        param_names=np.array(param_names, dtype="S"),
    )

    ncols = 3
    nrows = int(np.ceil(P / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12.0, 10.0))
    axes = np.asarray(axes).reshape(-1)

    edges = np.linspace(0, S, bins + 1)

    for i in range(P):
        ax = axes[i]
        ax.hist(ranks[:, i], bins=edges, density=True, alpha=0.85)
        ax.set_title(param_names[i])
        ax.set_xlabel("rank")
        ax.set_ylabel("density")
        ax.grid(True, alpha=0.2)

    for j in range(P, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_out, "sbc_rank_hist.png"), dpi=250)
    plt.close()


def copy_nll_hist(plots_out: str, fig_out: str, split: str) -> None:
    src = os.path.join(plots_out, "eval_hybrid_ens", f"nllz_hist_{split}.png")
    dst = os.path.join(fig_out, f"nllz_hist_{split}.png")
    if os.path.exists(src):
        shutil.copy(src, dst)
    else:
        print("WARNING: nll histogram not found at", src)


def info_gain_bits(plots_out: str, data_out: str, fig_out: str, split: str, *, bins: int = 60) -> None:
    d = _read_eval_npz(os.path.join(plots_out, "eval_hybrid_ens"), split)
    meta = np.load(os.path.join(data_out, "param_meta.npz"), allow_pickle=True)

    param_names = [_decode(x) for x in meta["param_names"]]
    roles = [_decode(x) for x in meta["role"]] if "role" in meta.files else ["unknown"] * len(param_names)
    low = meta["prior_low"].astype(float)
    high = meta["prior_high"].astype(float)
    prior_dist = [_decode(x) for x in meta["prior_dist"]]
    prior_params = meta["prior_params"].astype(float)
    prior_family_theta = [_decode(x) for x in meta["prior_family_theta"]] if "prior_family_theta" in meta.files else prior_dist

    theta_true = d["theta_true"].astype(float)
    post = d["theta_samples"].astype(float)
    P = theta_true.shape[1]

    def hist_prob(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
        h, _ = np.histogram(x, bins=edges)
        h = h.astype(float) + 1e-12
        return h / h.sum()

    def phi(x: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

    def proposal_prior_bin_prob(i: int, edges: np.ndarray) -> np.ndarray:
        left = np.maximum(edges[:-1], low[i])
        right = np.minimum(edges[1:], high[i])
        mass = np.zeros(len(edges) - 1, dtype=float)
        valid = right > left
        if not np.any(valid):
            mass[:] = 1.0 / len(mass)
            return mass

        fam = prior_dist[i]
        p1 = float(prior_params[i, 0])
        p2 = float(prior_params[i, 1])

        if fam == "trunc_gamma":
            norm = gammainc(p1, high[i] / p2) - gammainc(p1, low[i] / p2)
            mass[valid] = (
                gammainc(p1, right[valid] / p2) - gammainc(p1, left[valid] / p2)
            ) / max(norm, 1e-12)
        elif fam == "trunc_normal":
            alpha = (low[i] - p1) / p2
            beta = (high[i] - p1) / p2
            norm = phi(beta) - phi(alpha)
            mass[valid] = (
                phi((right[valid] - p1) / p2) - phi((left[valid] - p1) / p2)
            ) / max(norm, 1e-12)
        else:
            raise ValueError(f"Unknown prior family for info gain: {fam}")

        mass = np.clip(mass, 1e-12, None)
        return mass / mass.sum()

    rows: List[Dict[str, float]] = []
    for i in range(P):
        edges = np.linspace(low[i], high[i], bins + 1)
        p = proposal_prior_bin_prob(i, edges)
        kls = []
        for n in range(theta_true.shape[0]):
            q = hist_prob(post[n, :, i], edges)
            kls.append(np.sum(q * (np.log(q) - np.log(p))))
        rows.append(
            {
                "param": param_names[i],
                "role": roles[i],
                "prior_family_theta": prior_family_theta[i],
                "support_low": float(low[i]),
                "support_high": float(high[i]),
                "info_gain_bits": float(np.mean(kls) / np.log(2.0)),
                "prior_reference": "proposal_prior_theta",
                "prior_reference_note": "theta-space proposal prior from saved param_meta; not an acceptance-replayed effective prior",
            }
        )

    out = pd.DataFrame(rows)
    csv_path = os.path.join(fig_out, f"info_gain_bits_{split}.csv")
    out.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.bar(out["param"], out["info_gain_bits"])
    ax.set_ylabel("Information gain (bits)")
    ax.set_title(f"Marginal information gain vs proposal prior (theta-space) — {split}")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_out, f"info_gain_bits_{split}.png"), dpi=250)
    plt.close()


def make_ablation_summary(plots_out: str, fig_out: str, split: str) -> None:
    candidates = {
        "Hybrid + param token + fullcov": os.path.join(plots_out, "eval_hybrid_ens"),
        "Hybrid + param token + diag": os.path.join(plots_out, "eval_hybrid_diag_ens"),
        "Hybrid − param token + fullcov": os.path.join(plots_out, "eval_hybrid_noparamtoken_ens"),
        "Hybrid BiLSTM + fullcov": os.path.join(plots_out, "eval_hybrid_bilstm_ens"),
    }

    rows: List[Dict[str, float]] = []
    scopes_by_setting: Dict[str, set] = {}

    for label, d in candidates.items():
        metrics_path = os.path.join(d, f"metrics_{split}.csv")
        if not os.path.exists(metrics_path):
            continue
        summary_df = _read_metric_summary(d, split)
        scopes_by_setting[label] = set(summary_df["summary_scope"].astype(str).tolist())
        for _, srow in summary_df.iterrows():
            row: Dict[str, float] = {
                "setting": label,
                "summary_scope": str(srow["summary_scope"]),
                "summary_role": str(srow["summary_role"]),
                "n_params": int(srow["n_params"]),
            }
            for col in SUMMARY_NUMERIC_COLS:
                row[col] = float(srow[col]) if pd.notna(srow[col]) else float("nan")
            rows.append(row)

    if not rows:
        return

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(fig_out, f"ablation_summary_{split}.csv"), index=False)

    if scopes_by_setting and all("internal_only_7" in scopes for scopes in scopes_by_setting.values()):
        primary_scope = "internal_only_7"
        scope_label = "internal model parameters only"
    else:
        primary_scope = "legacy_all_9"
        scope_label = "all 9 stored quantities"

    plot_df = out_df.loc[out_df["summary_scope"] == primary_scope].copy()
    if plot_df.empty:
        plot_df = out_df.loc[out_df["summary_scope"] == "legacy_all_9"].copy()
        scope_label = "all 9 stored quantities"

    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.bar(plot_df["setting"], plot_df["pearson_mean"])
    ax.set_ylabel("Mean Pearson r")
    ax.set_title(f"Ablations (mean recoverability; {scope_label}) — {split}")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_out, f"ablation_mean_pearson_{split}.png"), dpi=250)
    plt.close()


def run_ppc(plots_out: str, fig_out: str, split: str, *, n_examples: int, n_ppc_sims: int, seed: int) -> List[str]:
    eval_npz = os.path.join(plots_out, "eval_hybrid_ens", f"eval_{split}_outputs.npz")
    if not os.path.exists(eval_npz):
        eval_npz = os.path.join(plots_out, "eval_hybrid_ens", "eval_test_outputs.npz")

    cmd = [
        sys.executable,
        "-m",
        "eval.ppc",
        "--eval-npz",
        eval_npz,
        "--out",
        fig_out,
        "--n-examples",
        str(n_examples),
        "--n-ppc-sims",
        str(n_ppc_sims),
        "--seed",
        str(seed),
    ]

    print("[PPC]", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=BASE_DIR)
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-out", required=True)
    ap.add_argument("--plots-out", required=True)
    ap.add_argument("--fig-out", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])

    ap.add_argument("--run-ppc", action="store_true")
    ap.add_argument("--ppc-n-examples", type=int, default=6)
    ap.add_argument("--ppc-n-sims", type=int, default=50)

    ap.add_argument("--run-sweeps", action="store_true")
    ap.add_argument(
        "--sweeps-model-dirs",
        type=str,
        nargs="+",
        default=None,
        help="Model run dirs (3 seeds) to use for sweeps; only used if --run-sweeps.",
    )
    ap.add_argument("--sweeps-n-eval", type=int, default=1500)
    ap.add_argument("--sweeps-n-post", type=int, default=200)

    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    _ensure_dir(args.fig_out)
    _set_paper_rcparams()

    ppc_cmd: List[str] = []
    sweeps_cmd: List[str] = []

    make_recoverability_figures(args.plots_out, args.fig_out, args.split)
    make_architecture_compare_figures(args.plots_out, args.fig_out, args.split)
    make_scatter_and_residual_figures(args.plots_out, args.fig_out, args.split)
    make_coverage_curve(args.plots_out, args.fig_out, args.split)
    make_sbc_rank_hist(args.plots_out, args.fig_out, args.split)
    copy_nll_hist(args.plots_out, args.fig_out, args.split)
    info_gain_bits(args.plots_out, args.data_out, args.fig_out, args.split)
    make_ablation_summary(args.plots_out, args.fig_out, args.split)

    if args.run_ppc:
        ppc_cmd = run_ppc(
            args.plots_out,
            args.fig_out,
            args.split,
            n_examples=args.ppc_n_examples,
            n_ppc_sims=args.ppc_n_sims,
            seed=args.seed,
        )

    if args.run_sweeps:
        if not args.sweeps_model_dirs:
            raise SystemExit(
                "--run-sweeps was set but --sweeps-model-dirs was not provided. "
                "Pass the same three dirs you use for eval_hybrid_ens (seed0/1/2)."
            )

        help_txt = subprocess.run(
            [sys.executable, "-m", "eval.generalization_sweeps", "--help"],
            capture_output=True,
            text=True,
            check=False,
            cwd=BASE_DIR,
        ).stdout
        supports_data_out = "--data-out" in help_txt

        cmd = [sys.executable, "-m", "eval.generalization_sweeps"]
        if supports_data_out:
            cmd += ["--data-out", args.data_out]
        else:
            if os.path.exists("data_out") and not os.path.islink("data_out"):
                raise SystemExit("./data_out exists and is not a symlink. Rename/delete it, then rerun.")
            if os.path.islink("data_out"):
                os.unlink("data_out")
            os.symlink(os.path.abspath(args.data_out), "data_out")

        cmd += [
            "--model-dirs",
            *args.sweeps_model_dirs,
            "--features",
            "hybrid",
            "--split",
            args.split,
            "--n-eval",
            str(args.sweeps_n_eval),
            "--n-post-samples",
            str(args.sweeps_n_post),
            "--seed",
            str(args.seed),
            "--out-dir",
            args.fig_out,
        ]

        sweeps_cmd = list(cmd)
        print("[SWEEPS]", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=BASE_DIR)

    eval_dirs = {}
    if os.path.isdir(args.plots_out):
        for name in sorted(os.listdir(args.plots_out)):
            cand = os.path.join(args.plots_out, name)
            if os.path.isdir(cand) and name.startswith("eval_"):
                eval_dirs[name] = collect_eval_dir_metadata(cand, args.split)

    generated_files = {}
    png_count = 0
    csv_count = 0
    for name in sorted(os.listdir(args.fig_out)):
        cand = os.path.join(args.fig_out, name)
        if not os.path.isfile(cand):
            continue
        generated_files[name] = file_fingerprint(cand)
        if name.endswith(".png"):
            png_count += 1
        if name.endswith(".csv"):
            csv_count += 1

    fig_manifest = build_base_manifest("figure_generation_run", BASE_DIR)
    fig_manifest["data"] = collect_prepared_data_metadata(args.data_out)
    fig_manifest["plots_out"] = {
        "path": os.path.abspath(args.plots_out),
        "eval_dirs": eval_dirs,
    }
    fig_manifest["figures"] = {
        "split": args.split,
        "seed": int(args.seed),
        "run_ppc": bool(args.run_ppc),
        "ppc_n_examples": int(args.ppc_n_examples),
        "ppc_n_sims": int(args.ppc_n_sims),
        "ppc_command": ppc_cmd,
        "run_sweeps": bool(args.run_sweeps),
        "sweeps_model_dirs": [os.path.abspath(x) for x in (args.sweeps_model_dirs or [])],
        "sweeps_n_eval": int(args.sweeps_n_eval),
        "sweeps_n_post": int(args.sweeps_n_post),
        "sweeps_command": sweeps_cmd,
    }
    fig_manifest["outputs"] = {
        "fig_out": os.path.abspath(args.fig_out),
        "file_count": int(len(generated_files)),
        "png_count": int(png_count),
        "csv_count": int(csv_count),
        "files": generated_files,
    }
    manifest_path = write_manifest(os.path.join(args.fig_out, "figure_manifest.json"), fig_manifest)
    print("Wrote", manifest_path)

    print("All figures written to:", args.fig_out)


if __name__ == "__main__":
    main()
