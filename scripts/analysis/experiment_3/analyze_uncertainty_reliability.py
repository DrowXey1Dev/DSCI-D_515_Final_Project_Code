#!/usr/bin/env python3
"""
Now we analyze experiment 3 SEA-RAFT uncertainty reliability

The model-derived scores are evaluated against direct ground-truth error. Our primary metrics will be:

- AUROC: ability to rank EPE > threshold pixels above lower-error pixels.
- AUPRC: precision-recall performance under class imbalance.
- Spearman correlation: monotonic association with continuous EPE.
- AURC: selective-prediction risk; lower is better.
- Risk at 50% coverage: mean EPE among the 50% lowest-score pixels.
- Mixture-of-Laplace NLL: proper probabilistic score; lower is better.

Inferential summaries use one value per Sintel sequence.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "src" / "SEA-RAFT").is_dir():
            return candidate
    raise RuntimeError("Could not locate project root containing src/SEA-RAFT.")


PROJECT = find_project_root()


def bootstrap_mean_ci(
    values: pd.Series,
    *,
    repetitions: int,
    seed: int,
) -> tuple[float, float]:
    array = values.dropna().to_numpy(dtype=float)

    if array.size == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    draws = rng.choice(
        array,
        size=(int(repetitions), array.size),
        replace=True,
    )
    means = draws.mean(axis=1)

    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def safe_wilcoxon(values: pd.Series) -> float:
    array = values.dropna().to_numpy(dtype=float)

    if array.size == 0:
        return float("nan")

    if np.allclose(array, 0.0):
        return 1.0

    return float(
        wilcoxon(
            array,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        ).pvalue
    )


def summarize_score_metrics(
    data: pd.DataFrame,
    *,
    bootstrap_repetitions: int,
    seed: int,
) -> pd.DataFrame:
    metrics = [
        "positive_fraction",
        "auroc",
        "auprc",
        "spearman",
        "aurc",
        "risk_at_50_coverage",
    ]

    rows: list[dict[str, Any]] = []

    group_columns = [
        "rendering",
        "stage",
        "stage_name",
        "region",
        "score_name",
    ]

    for key, group in data.groupby(group_columns, sort=True):
        base = dict(zip(group_columns, key))
        base["scene_count"] = int(group["scene"].nunique())
        base["sample_count_total"] = int(group["sample_count"].sum())

        for metric_index, metric in enumerate(metrics):
            values = group[metric].dropna()
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                repetitions=bootstrap_repetitions,
                seed=seed
                + int(base["stage"]) * 100
                + metric_index
                + sum(ord(c) for c in str(base["score_name"]))
                + sum(ord(c) for c in str(base["region"]))
                + sum(ord(c) for c in str(base["rendering"])),
            )
            base[f"{metric}_mean"] = float(values.mean())
            base[f"{metric}_median"] = float(values.median())
            base[f"{metric}_ci95_low"] = ci_low
            base[f"{metric}_ci95_high"] = ci_high

        rows.append(base)

    return pd.DataFrame(rows).sort_values(group_columns)


def summarize_exact_metrics(
    data: pd.DataFrame,
    *,
    bootstrap_repetitions: int,
    seed: int,
) -> pd.DataFrame:
    metrics = [
        "epe_mean_exact",
        "bad_fraction_exact",
        "mol_nll_mean_exact",
        "mol_heatmap_mean_exact",
        "expected_scale_mean_exact",
        "mixture_entropy_mean_exact",
    ]

    rows: list[dict[str, Any]] = []
    group_columns = [
        "rendering",
        "stage",
        "stage_name",
        "region",
    ]

    for key, group in data.groupby(group_columns, sort=True):
        base = dict(zip(group_columns, key))
        base["scene_count"] = int(group["scene"].nunique())
        base["pixel_count_total"] = int(group["pixel_count"].sum())

        for metric_index, metric in enumerate(metrics):
            values = group[metric].dropna()
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                repetitions=bootstrap_repetitions,
                seed=seed
                + int(base["stage"]) * 100
                + metric_index
                + sum(ord(c) for c in str(base["region"]))
                + sum(ord(c) for c in str(base["rendering"])),
            )
            base[f"{metric}_mean"] = float(values.mean())
            base[f"{metric}_median"] = float(values.median())
            base[f"{metric}_ci95_low"] = ci_low
            base[f"{metric}_ci95_high"] = ci_high

        rows.append(base)

    return pd.DataFrame(rows).sort_values(group_columns)


def score_contrasts(
    data: pd.DataFrame,
    *,
    bootstrap_repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """
    Compare mol_heatmap against simple baselines at the final all-valid stage.

    advantage is defined so positive always means mol_heatmap is better:
      - AUROC/AUPRC/Spearman: model - baseline
      - AURC/Risk50: baseline - model
    """

    final_stage = int(data["stage"].max())
    subset = data[
        (data["stage"] == final_stage)
        & (data["region"] == "all_valid")
    ].copy()

    baselines = [
        "flow_magnitude",
        "refinement_delta",
    ]
    metrics = {
        "auroc": "higher",
        "auprc": "higher",
        "spearman": "higher",
        "aurc": "lower",
        "risk_at_50_coverage": "lower",
    }

    rows: list[dict[str, Any]] = []

    for rendering in sorted(subset["rendering"].unique()):
        rendering_data = subset[subset["rendering"] == rendering]

        model = rendering_data[
            rendering_data["score_name"] == "mol_heatmap"
        ].set_index("scene")

        for baseline_name in baselines:
            baseline = rendering_data[
                rendering_data["score_name"] == baseline_name
            ].set_index("scene")

            common_scenes = model.index.intersection(baseline.index)

            for metric_index, (metric, direction) in enumerate(metrics.items()):
                model_values = model.loc[common_scenes, metric]
                baseline_values = baseline.loc[common_scenes, metric]

                valid = model_values.notna() & baseline_values.notna()
                model_values = model_values[valid]
                baseline_values = baseline_values[valid]

                if direction == "higher":
                    advantage = model_values - baseline_values
                else:
                    advantage = baseline_values - model_values

                ci_low, ci_high = bootstrap_mean_ci(
                    advantage,
                    repetitions=bootstrap_repetitions,
                    seed=seed
                    + metric_index
                    + sum(ord(c) for c in rendering)
                    + sum(ord(c) for c in baseline_name),
                )

                rows.append(
                    {
                        "rendering": rendering,
                        "stage": final_stage,
                        "region": "all_valid",
                        "model_score": "mol_heatmap",
                        "baseline_score": baseline_name,
                        "metric": metric,
                        "direction": direction,
                        "scene_count": int(advantage.size),
                        "model_mean": float(model_values.mean()),
                        "baseline_mean": float(baseline_values.mean()),
                        "model_advantage_mean": float(advantage.mean()),
                        "model_advantage_median": float(advantage.median()),
                        "advantage_ci95_low": ci_low,
                        "advantage_ci95_high": ci_high,
                        "wilcoxon_p": safe_wilcoxon(advantage),
                    }
                )

    return pd.DataFrame(rows)


def save_auroc_stage_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    selected_scores = [
        "mol_heatmap",
        "expected_scale",
        "mixture_entropy",
        "flow_magnitude",
        "refinement_delta",
    ]

    data = summary[
        (summary["region"] == "all_valid")
        & summary["score_name"].isin(selected_scores)
    ]

    renderings = sorted(data["rendering"].unique())
    for rendering in renderings:
        figure, axis = plt.subplots(figsize=(8.0, 5.0))
        rendering_data = data[data["rendering"] == rendering]

        for score_name in selected_scores:
            group = rendering_data[
                rendering_data["score_name"] == score_name
            ].sort_values("stage")
            if group.empty:
                continue
            axis.plot(
                group["stage"],
                group["auroc_mean"],
                marker="o",
                label=score_name.replace("_", " "),
            )

        axis.axhline(0.5, linewidth=1)
        axis.set_ylim(0.4, 1.0)
        axis.set_xlabel("Prediction stage (0 = initial regression)")
        axis.set_ylabel("Sequence-mean AUROC for EPE > 3")
        axis.set_xticks(sorted(rendering_data["stage"].unique()))
        axis.set_title(rendering.capitalize())
        axis.legend()
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(
            output_path.with_name(
                f"{output_path.stem}_{rendering}{output_path.suffix}"
            ),
            dpi=180,
        )
        plt.close(figure)


def save_final_region_auroc_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    final_stage = int(summary["stage"].max())
    data = summary[
        (summary["stage"] == final_stage)
        & (summary["score_name"] == "mol_heatmap")
    ].copy()

    selected_regions = [
        "all_valid",
        "occluded",
        "visible",
        "motion_boundary",
        "non_boundary",
        "visible_boundary",
        "visible_non_boundary",
    ]
    data = data[data["region"].isin(selected_regions)]

    for rendering in sorted(data["rendering"].unique()):
        group = data[data["rendering"] == rendering].copy()
        group = group.sort_values("auroc_mean", ascending=False)

        figure, axis = plt.subplots(figsize=(9.0, 5.2))
        y = group["auroc_mean"].to_numpy()
        lower = y - group["auroc_ci95_low"].to_numpy()
        upper = group["auroc_ci95_high"].to_numpy() - y

        axis.bar(
            group["region"].str.replace("_", " "),
            y,
            yerr=np.vstack([lower, upper]),
            capsize=3,
        )
        axis.axhline(0.5, linewidth=1)
        axis.set_ylim(0.4, 1.0)
        axis.set_ylabel("Sequence-mean AUROC for EPE > 3")
        axis.set_title(rendering.capitalize())
        axis.tick_params(axis="x", rotation=35)
        axis.grid(True, axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(
            output_path.with_name(
                f"{output_path.stem}_{rendering}{output_path.suffix}"
            ),
            dpi=180,
        )
        plt.close(figure)


def save_decile_plot(
    deciles: pd.DataFrame,
    output_path: Path,
) -> None:
    final_stage = int(deciles["stage"].max())
    data = deciles[
        (deciles["stage"] == final_stage)
        & (deciles["region"] == "all_valid")
        & (deciles["score_name"] == "mol_heatmap")
    ]

    summary = (
        data.groupby(["rendering", "decile"], as_index=False)
        .agg(
            epe_mean=("epe_mean", "mean"),
            bad_fraction=("bad_fraction", "mean"),
        )
    )

    figure, axis = plt.subplots(figsize=(7.8, 5.0))

    for rendering, group in summary.groupby("rendering", sort=False):
        axis.plot(
            group["decile"],
            group["epe_mean"],
            marker="o",
            label=rendering,
        )

    axis.set_xlabel("Uncertainty decile (1 = lowest, 10 = highest)")
    axis.set_ylabel("Mean endpoint error")
    axis.set_xticks(range(1, 11))
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_risk_coverage_plot(
    risks: pd.DataFrame,
    output_path: Path,
) -> None:
    final_stage = int(risks["stage"].max())
    selected_scores = [
        "mol_heatmap",
        "flow_magnitude",
        "refinement_delta",
    ]

    data = risks[
        (risks["stage"] == final_stage)
        & (risks["region"] == "all_valid")
        & risks["score_name"].isin(selected_scores)
    ]

    summary = (
        data.groupby(
            ["rendering", "score_name", "coverage"],
            as_index=False,
        )
        .agg(risk_mean_epe=("risk_mean_epe", "mean"))
    )

    for rendering in sorted(summary["rendering"].unique()):
        figure, axis = plt.subplots(figsize=(7.8, 5.0))
        rendering_data = summary[summary["rendering"] == rendering]

        for score_name, group in rendering_data.groupby(
            "score_name",
            sort=False,
        ):
            axis.plot(
                group["coverage"],
                group["risk_mean_epe"],
                marker="o",
                label=score_name.replace("_", " "),
            )

        axis.set_xlabel("Coverage retained")
        axis.set_ylabel("Mean EPE among retained pixels")
        axis.set_title(rendering.capitalize())
        axis.legend()
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(
            output_path.with_name(
                f"{output_path.stem}_{rendering}{output_path.suffix}"
            ),
            dpi=180,
        )
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Experiment 4 uncertainty reliability."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(PROJECT / "results" / "experiment4"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT / "results" / "experiment4" / "analysis"),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=515)
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    exact = pd.read_csv(input_dir / "sequence_exact_metrics.csv")
    scores = pd.read_csv(input_dir / "sequence_score_metrics.csv")
    deciles = pd.read_csv(input_dir / "sequence_decile_metrics.csv")
    risks = pd.read_csv(input_dir / "sequence_risk_coverage.csv")

    score_summary = summarize_score_metrics(
        scores,
        bootstrap_repetitions=int(args.bootstrap_repetitions),
        seed=int(args.seed),
    )
    score_summary.to_csv(
        output_dir / "score_performance_summary.csv",
        index=False,
    )

    exact_summary = summarize_exact_metrics(
        exact,
        bootstrap_repetitions=int(args.bootstrap_repetitions),
        seed=int(args.seed),
    )
    exact_summary.to_csv(
        output_dir / "probabilistic_summary.csv",
        index=False,
    )

    contrasts = score_contrasts(
        scores,
        bootstrap_repetitions=int(args.bootstrap_repetitions),
        seed=int(args.seed),
    )
    contrasts.to_csv(
        output_dir / "score_baseline_contrasts.csv",
        index=False,
    )

    save_auroc_stage_plot(
        score_summary,
        output_dir / "auroc_by_stage.png",
    )
    save_final_region_auroc_plot(
        score_summary,
        output_dir / "final_stage_regional_auroc.png",
    )
    save_decile_plot(
        deciles,
        output_dir / "uncertainty_decile_epe.png",
    )
    save_risk_coverage_plot(
        risks,
        output_dir / "risk_coverage.png",
    )

    final_stage = int(score_summary["stage"].max())

    print("\nExperiment 4: Final-stage all-valid score performance")
    print(
        score_summary[
            (score_summary["stage"] == final_stage)
            & (score_summary["region"] == "all_valid")
        ][
            [
                "rendering",
                "score_name",
                "scene_count",
                "positive_fraction_mean",
                "auroc_mean",
                "auroc_ci95_low",
                "auroc_ci95_high",
                "auprc_mean",
                "spearman_mean",
                "aurc_mean",
                "risk_at_50_coverage_mean",
            ]
        ]
        .sort_values(["rendering", "auroc_mean"], ascending=[True, False])
        .to_string(index=False)
    )

    print("\nExperiment 4: Final-stage mol_heatmap regional performance")
    print(
        score_summary[
            (score_summary["stage"] == final_stage)
            & (score_summary["score_name"] == "mol_heatmap")
        ][
            [
                "rendering",
                "region",
                "scene_count",
                "positive_fraction_mean",
                "auroc_mean",
                "auroc_ci95_low",
                "auroc_ci95_high",
                "auprc_mean",
                "spearman_mean",
                "aurc_mean",
            ]
        ]
        .sort_values(["rendering", "region"])
        .to_string(index=False)
    )

    print("\nExperiment 4: mol_heatmap advantage over simple baselines")
    print(contrasts.to_string(index=False))

    print("\nInterpretation:")
    print("  AUROC/AUPRC/Spearman: higher is better.")
    print("  AURC and risk at 50% coverage: lower is better.")
    print("  AUROC = 0.5 indicates random ranking.")
    print(
        "  A positive model_advantage means mol_heatmap outperformed "
        "the named baseline under the metric's proper direction."
    )

    print(f"\nAnalysis written to: {output_dir}")


if __name__ == "__main__":
    main()
