"""Focused, one-page vector figures for the three experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_LABELS = {
    "OhioT1DM": "OhioT1DM",
    "MIMIC": "MIMIC",
    "PhysioNetCinC": "PhysioNet CinC",
    "Pooled": "Equal-weight pooled",
}
COLORS = {
    "OhioT1DM": "#0072B2",
    "MIMIC": "#D55E00",
    "PhysioNetCinC": "#009E73",
    "Pooled": "#202020",
}


def _style():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _finish(fig, path: Path, synthetic: bool, note: str | None = None):
    if synthetic:
        fig.text(
            0.995,
            0.005,
            "SYNTHETIC PIPELINE VALIDATION — NOT PAPER RESULTS",
            ha="right",
            va="bottom",
            fontsize=6,
            color="#8B0000",
        )
    elif note:
        fig.text(0.995, 0.005, note, ha="right", va="bottom", fontsize=6, color="#444444")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_risk_validity(
    records: pd.DataFrame,
    path: Path,
    *,
    synthetic=False,
    note=None,
    primary_only=False,
    include_pooled=True,
    show_title=True,
):
    _style()
    primary_favorable = bool(records.loc[records.dataset == "Pooled", "ci_low"].iloc[0] > 0)
    panels = 1 if primary_only or primary_favorable else 2
    fig, axes = plt.subplots(1, panels, figsize=(6.8 if panels == 2 else 4.2, 2.45), squeeze=False)
    primary = axes[0, 0]
    requested_order = ["OhioT1DM", "MIMIC", "PhysioNetCinC"]
    if include_pooled:
        requested_order.append("Pooled")
    order = [name for name in requested_order if name in set(records.dataset)]
    y = np.arange(len(order))[::-1]
    for position, dataset in zip(y, order):
        row = records.loc[records.dataset == dataset].iloc[0]
        primary.errorbar(
            row.estimate,
            position,
            xerr=[[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
            fmt="D" if dataset == "Pooled" else "o",
            color=COLORS[dataset],
            capsize=3,
            markersize=5,
        )
    primary.axvline(0, color="#777777", lw=1, ls="--")
    primary.set_yticks(y)
    primary.set_yticklabels([DATASET_LABELS[name] for name in order])
    primary.set_xlim(-1, 1)
    primary.set_xlabel(r"Partial Spearman $\rho(I_p, V_p\mid D_p)$")
    if show_title:
        primary.set_title("Incremental association with held-out vulnerability", loc="left")

    if panels == 2:
        secondary = axes[0, 1]
        dataset_rows = records[records.dataset != "Pooled"]
        values = dataset_rows.secondary.to_numpy(dtype=float)
        labels = [DATASET_LABELS[name] for name in dataset_rows.dataset]
        positions = np.arange(len(values))[::-1]
        secondary.barh(positions, values, color=[COLORS[name] for name in dataset_rows.dataset])
        secondary.axvline(0, color="#777777", lw=1, ls="--")
        secondary.set_yticks(positions)
        secondary.set_yticklabels(labels)
        secondary.set_xlabel(r"Cross-validated $\Delta R^2$")
        secondary.set_title("Prespecified secondary", loc="left")
    fig.tight_layout()
    _finish(fig, path, synthetic, note)


def _hierarchical_interval(values, *, iterations: int, seed: int):
    """Bootstrap detector/attack cells, then folds within each selected cell."""

    rng = np.random.default_rng(seed)
    grouped = [group.to_numpy(dtype=float) for _, group in values.groupby(["detector", "attack"])["delta"]]
    estimates = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        selected = rng.integers(0, len(grouped), len(grouped))
        cell_means = []
        for index in selected:
            cell = grouped[index]
            cell_means.append(np.mean(rng.choice(cell, size=len(cell), replace=True)))
        estimates[iteration] = np.mean(cell_means)
    return float(np.mean([np.mean(cell) for cell in grouped])), *map(float, np.quantile(estimates, [0.025, 0.975]))


def plot_discrimination(
    paired: pd.DataFrame,
    path: Path,
    *,
    bootstrap_iterations=10_000,
    seed=20260819,
    synthetic=False,
    summaries=None,
    note=None,
):
    _style()
    if summaries is None:
        primary_summary = {}
        secondary_summary = {}
        for dataset, group in paired.groupby("dataset"):
            primary = group.rename(columns={"delta_auprc": "delta"})
            secondary = group.rename(columns={"delta_recall_at_fpr": "delta"})
            primary_summary[dataset] = _hierarchical_interval(primary, iterations=bootstrap_iterations, seed=seed)
            secondary_summary[dataset] = _hierarchical_interval(secondary, iterations=bootstrap_iterations, seed=seed + 1)
        pooled_primary = np.mean([value[0] for value in primary_summary.values()])
        pooled_low = np.mean([value[1] for value in primary_summary.values()])
    else:
        primary_rows = summaries[summaries.metric == "delta_auprc"]
        secondary_rows = summaries[summaries.metric == "delta_recall_at_fpr"]
        primary_summary = {
            row.dataset: (row.estimate, row.ci_low, row.ci_high)
            for row in primary_rows.itertuples()
            if row.dataset != "Pooled"
        }
        secondary_summary = {
            row.dataset: (row.estimate, row.ci_low, row.ci_high)
            for row in secondary_rows.itertuples()
            if row.dataset != "Pooled"
        }
        pooled = primary_rows[primary_rows.dataset == "Pooled"].iloc[0]
        pooled_primary, pooled_low = float(pooled.estimate), float(pooled.ci_low)
    primary_favorable = pooled_primary > 0 and pooled_low > 0
    panels = 1 if primary_favorable else 2
    fig, axes = plt.subplots(1, panels, figsize=(7.2 if panels == 2 else 4.6, 2.85), squeeze=False)

    def draw(ax, column, summary, xlabel, title):
        datasets = [name for name in ["OhioT1DM", "MIMIC", "PhysioNetCinC"] if name in summary]
        rng = np.random.default_rng(seed)
        for index, dataset in enumerate(datasets):
            group = paired[paired.dataset == dataset]
            cell_means = group.groupby(["detector", "attack"])[column].mean().to_numpy()
            jitter = rng.uniform(-0.10, 0.10, size=len(cell_means))
            ax.scatter(cell_means, index + jitter, s=13, alpha=0.35, color=COLORS[dataset], edgecolors="none")
            estimate, low, high = summary[dataset]
            ax.errorbar(
                estimate,
                index,
                xerr=[[estimate - low], [high - estimate]],
                fmt="D",
                color=COLORS[dataset],
                capsize=3,
                markersize=5,
            )
        ax.axvline(0, color="#777777", lw=1, ls="--")
        ax.set_yticks(range(len(datasets)))
        ax.set_yticklabels([DATASET_LABELS[name] for name in datasets])
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")

    draw(
        axes[0, 0],
        "delta_auprc",
        primary_summary,
        r"$\Delta$ AUPRC at 5% prevalence",
        "ROAST versus all-patient benign training",
    )
    if panels == 2:
        draw(
            axes[0, 1],
            "delta_recall_at_fpr",
            secondary_summary,
            r"$\Delta$ recall at 5% FPR",
            "Prespecified secondary",
        )
    fig.tight_layout()
    _finish(fig, path, synthetic, note)


def plot_break_even(records: pd.DataFrame, path: Path, *, synthetic=False):
    _style()
    finite = np.isfinite(records[["cycles", "ci_low", "ci_high"]].to_numpy(dtype=float)).all(axis=1)
    primary_favorable = bool(finite.all())
    panels = 1 if primary_favorable else 2
    fig, axes = plt.subplots(1, panels, figsize=(6.8 if panels == 2 else 4.5, 2.7), squeeze=False)
    primary = axes[0, 0]
    datasets = [name for name in ["OhioT1DM", "MIMIC", "PhysioNetCinC"] if name in set(records.dataset)]
    y = np.arange(len(datasets))[::-1]
    for position, dataset in zip(y, datasets):
        row = records.loc[records.dataset == dataset].iloc[0]
        if np.isfinite(row.cycles):
            low = min(float(row.cycles), max(float(row.ci_low), 1e-3)) if np.isfinite(row.ci_low) else float(row.cycles)
            high = max(float(row.cycles), float(row.ci_high), low) if np.isfinite(row.ci_high) else float(row.cycles)
            primary.hlines(position, 1e-3, row.cycles, color=COLORS[dataset], lw=2)
            primary.errorbar(
                row.cycles,
                position,
                xerr=[[row.cycles - low], [high - row.cycles]],
                fmt="o",
                capsize=3,
                color=COLORS[dataset],
            )
            annotation = f"{row.cycles:.2f} cycles"
            if not np.isfinite(row.ci_high):
                annotation += "; CI unbounded"
            primary.annotate(annotation, (row.cycles, position), xytext=(5, 5), textcoords="offset points")
        else:
            primary.annotate(
                "no break-even",
                (1, position),
                xytext=(5, 6),
                textcoords="offset points",
                color=COLORS[dataset],
            )
    primary.axvline(1, color="#777777", lw=1, ls="--", label="one retraining")
    finite_values = records.loc[np.isfinite(records.cycles), "cycles"].to_numpy(dtype=float)
    max_value = max(2.0, float(np.max(finite_values)) * 1.7) if finite_values.size else 10.0
    primary.set_xscale("log")
    primary.set_xlim(1e-2, max_value)
    primary.set_yticks(y)
    primary.set_yticklabels([DATASET_LABELS[name] for name in datasets])
    primary.set_xlabel("Retraining cycles to amortize ROAST")
    primary.set_title("System-level break-even", loc="left")
    primary.legend(frameon=False, loc="lower right")

    if panels == 2:
        secondary = axes[0, 1]
        reductions = [records.loc[records.dataset == name, "training_reduction"].iloc[0] for name in datasets]
        secondary.barh(y, reductions, color=[COLORS[name] for name in datasets])
        secondary.axvline(0, color="#777777", lw=1, ls="--")
        secondary.set_yticks(y)
        secondary.set_yticklabels([DATASET_LABELS[name] for name in datasets])
        secondary.set_xlabel("Per-cycle training-time reduction")
        secondary.set_title("Prespecified secondary", loc="left")
    fig.tight_layout()
    _finish(fig, path, synthetic)
