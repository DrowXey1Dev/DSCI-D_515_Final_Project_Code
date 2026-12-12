#!/usr/bin/env python3
"""
Now we analyze experiment 5 controlled appearance perturbations. This one is particularly interesting. 

Our primary objectives are:
----------------
- paired perturbation-induced EPE change relative to unmodified Clean;
- paired change in high-error-pixel prevalence;
- paired change in SEA-RAFT mol_heatmap score;
- sequence-level confidence intervals and paired tests;
- comparison with the natural Clean-to-Final gap measured in Experiment 3;
- dose-response trends across perturbation strengths;
- regional concentration of perturbation-induced degradation.

A perturbation can reproduce part of the natural Final gap in two senses:
1. magnitude: similar mean increase in EPE;
2. pattern: sequence-level effects correlate with the natural Final gap.


"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "src" / "SEA-RAFT").is_dir():
            return candidate
    raise RuntimeError("Could not locate project root containing src/SEA-RAFT.")


PROJECT = find_project_root()


KEYS = [
    "dataset_index",
    "scene",
    "source_frame",
    "target_frame",
    "stage",
    "stage_name",
    "region",
]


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


def safe_spearman(
    x: pd.Series,
    y: pd.Series,
) -> float:
    valid = x.notna() & y.notna()
    x_array = x[valid].to_numpy(dtype=float)
    y_array = y[valid].to_numpy(dtype=float)

    if x_array.size < 3:
        return float("nan")

    if np.allclose(x_array, x_array[0]) or np.allclose(y_array, y_array[0]):
        return float("nan")

    return float(spearmanr(x_array, y_array).statistic)


def paired_effects(data: pd.DataFrame) -> pd.DataFrame:
    baseline = data[data["condition"] == "baseline"][
        KEYS
        + [
            "pixel_count",
            "epe_mean",
            "bad3_fraction",
            "mol_heatmap_mean",
        ]
    ].rename(
        columns={
            "pixel_count": "baseline_pixel_count",
            "epe_mean": "baseline_epe",
            "bad3_fraction": "baseline_bad3",
            "mol_heatmap_mean": "baseline_mol_heatmap",
        }
    )

    perturbed = data[data["condition"] != "baseline"].copy()

    merged = perturbed.merge(
        baseline,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    # A missing baseline row is a real structural error.
    missing_baseline = merged["_merge"] != "both"

    if missing_baseline.any():
        examples = merged.loc[
            missing_baseline,
            KEYS + ["condition"],
        ].head(10)

        raise ValueError(
            "Some perturbation rows have no matching baseline row.\n"
            f"Examples:\n{examples.to_string(index=False)}"
        )

    merged = merged.drop(columns="_merge")

    # Some region/image combinations legitimately contain zero pixels.
    # Their regional means are undefined, so exclude them from paired analysis.
    merged = merged[
        (merged["pixel_count"] > 0)
        & (merged["baseline_pixel_count"] > 0)
    ].copy()

    required = [
        "baseline_epe",
        "baseline_bad3",
        "baseline_mol_heatmap",
        "epe_mean",
        "bad3_fraction",
        "mol_heatmap_mean",
    ]

    unexpected_missing = merged[required].isna().any(axis=1)

    if unexpected_missing.any():
        examples = merged.loc[
            unexpected_missing,
            KEYS + ["condition", "pixel_count", "baseline_pixel_count"],
        ].head(10)

        raise ValueError(
            "Non-empty paired regions contain unexpected missing metrics.\n"
            f"Examples:\n{examples.to_string(index=False)}"
        )

    merged["delta_epe"] = (
        merged["epe_mean"]
        - merged["baseline_epe"]
    )

    merged["delta_bad3"] = (
        merged["bad3_fraction"]
        - merged["baseline_bad3"]
    )

    merged["delta_mol_heatmap"] = (
        merged["mol_heatmap_mean"]
        - merged["baseline_mol_heatmap"]
    )

    return merged

def attach_natural_final_gap(
    effects: pd.DataFrame,
    experiment3_path: Path,
) -> pd.DataFrame:
    natural = pd.read_csv(experiment3_path)

    natural_columns = [
        "scene",
        "source_frame",
        "target_frame",
        "stage",
        "stage_name",
        "region",
        "epe_gap_final_minus_clean",
    ]

    natural = natural[natural_columns].rename(
        columns={
            "epe_gap_final_minus_clean": "natural_final_gap"
        }
    )

    merged = effects.merge(
        natural,
        on=[
            "scene",
            "source_frame",
            "target_frame",
            "stage",
            "stage_name",
            "region",
        ],
        how="left",
        validate="many_to_one",
    )

    if merged["natural_final_gap"].isna().any():
        count = int(merged["natural_final_gap"].isna().sum())
        raise ValueError(
            f"Missing natural Final-gap matches for {count} perturbation rows."
        )

    merged["gap_difference_from_natural"] = (
        merged["delta_epe"] - merged["natural_final_gap"]
    )
    merged["absolute_gap_difference_from_natural"] = (
        merged["gap_difference_from_natural"].abs()
    )

    return merged


def scene_aggregate(effects: pd.DataFrame) -> pd.DataFrame:
    return (
        effects.groupby(
            [
                "scene",
                "condition",
                "family",
                "strength",
                "strength_label",
                "stage",
                "stage_name",
                "region",
            ],
            as_index=False,
        )
        .agg(
            frame_pair_count=("delta_epe", "size"),
            delta_epe=("delta_epe", "mean"),
            delta_bad3=("delta_bad3", "mean"),
            delta_mol_heatmap=("delta_mol_heatmap", "mean"),
            natural_final_gap=("natural_final_gap", "mean"),
            absolute_gap_difference_from_natural=(
                "absolute_gap_difference_from_natural",
                "mean",
            ),
        )
    )


def summarize_conditions(
    scene_effects: pd.DataFrame,
    *,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    group_columns = [
        "condition",
        "family",
        "strength",
        "strength_label",
        "stage",
        "stage_name",
        "region",
    ]

    for key, group in scene_effects.groupby(group_columns, sort=True):
        row = dict(zip(group_columns, key))
        row["scene_count"] = int(group["scene"].nunique())

        for metric_index, metric in enumerate(
            [
                "delta_epe",
                "delta_bad3",
                "delta_mol_heatmap",
                "natural_final_gap",
                "absolute_gap_difference_from_natural",
            ]
        ):
            values = group[metric]
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                repetitions=repetitions,
                seed=seed
                + metric_index
                + int(abs(float(row["strength"])) * 100)
                + sum(ord(c) for c in str(row["condition"]))
                + sum(ord(c) for c in str(row["region"])),
            )

            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_median"] = float(values.median())
            row[f"{metric}_ci95_low"] = ci_low
            row[f"{metric}_ci95_high"] = ci_high

        row["delta_epe_wilcoxon_p"] = safe_wilcoxon(
            group["delta_epe"]
        )

        natural_mean = float(group["natural_final_gap"].mean())
        row["natural_gap_fraction_reproduced"] = (
            float(group["delta_epe"].mean()) / natural_mean
            if not np.isclose(natural_mean, 0.0)
            else float("nan")
        )

        row["sequence_spearman_with_natural_gap"] = safe_spearman(
            group["delta_epe"],
            group["natural_final_gap"],
        )

        rows.append(row)

    return pd.DataFrame(rows).sort_values(group_columns)


def save_overall_condition_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    final_stage = int(summary["stage"].max())

    data = summary[
        (summary["stage"] == final_stage)
        & (summary["region"] == "all_valid")
    ].copy()

    data = data.sort_values("delta_epe_mean", ascending=False)

    figure, axis = plt.subplots(figsize=(11.0, 6.0))

    y = data["delta_epe_mean"].to_numpy()
    lower = y - data["delta_epe_ci95_low"].to_numpy()
    upper = data["delta_epe_ci95_high"].to_numpy() - y

    axis.bar(
        data["condition"],
        y,
        yerr=np.vstack([lower, upper]),
        capsize=3,
    )
    axis.axhline(0.0, linewidth=1)
    axis.set_ylabel("Perturbed EPE - baseline Clean EPE")
    axis.tick_params(axis="x", rotation=65)
    axis.grid(True, axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_natural_gap_fraction_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    final_stage = int(summary["stage"].max())

    data = summary[
        (summary["stage"] == final_stage)
        & (summary["region"] == "all_valid")
    ].copy()

    data = data.sort_values(
        "natural_gap_fraction_reproduced",
        ascending=False,
    )

    figure, axis = plt.subplots(figsize=(11.0, 6.0))
    axis.bar(
        data["condition"],
        data["natural_gap_fraction_reproduced"],
    )
    axis.axhline(0.0, linewidth=1)
    axis.axhline(1.0, linewidth=1)
    axis.set_ylabel("Fraction of natural Clean-to-Final mean gap reproduced")
    axis.tick_params(axis="x", rotation=65)
    axis.grid(True, axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_family_dose_response(
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    final_stage = int(summary["stage"].max())

    data = summary[
        (summary["stage"] == final_stage)
        & (summary["region"].isin(["all_valid", "visible_boundary"]))
    ]

    for family, family_data in data.groupby("family", sort=False):
        if family == "baseline":
            continue

        figure, axis = plt.subplots(figsize=(7.5, 4.8))

        for region, group in family_data.groupby("region", sort=False):
            group = group.sort_values("strength")
            axis.plot(
                group["strength"],
                group["delta_epe_mean"],
                marker="o",
                label=region.replace("_", " "),
            )

        axis.axhline(0.0, linewidth=1)
        axis.set_xlabel("Perturbation strength")
        axis.set_ylabel("Perturbed EPE - baseline Clean EPE")
        axis.set_title(family.replace("_", " "))
        axis.legend()
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(
            output_dir / f"dose_response_{family}.png",
            dpi=180,
        )
        plt.close(figure)


def save_uncertainty_response_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    final_stage = int(summary["stage"].max())

    data = summary[
        (summary["stage"] == final_stage)
        & (summary["region"] == "all_valid")
    ].copy()

    figure, axis = plt.subplots(figsize=(7.5, 5.2))

    for family, group in data.groupby("family", sort=False):
        axis.scatter(
            group["delta_epe_mean"],
            group["delta_mol_heatmap_mean"],
            label=family.replace("_", " "),
        )

    axis.axhline(0.0, linewidth=1)
    axis.axvline(0.0, linewidth=1)
    axis.set_xlabel("Mean EPE increase")
    axis.set_ylabel("Mean mol_heatmap increase")
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Experiment 5 controlled perturbations."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(
            PROJECT
            / "results"
            / "experiment5"
            / "perturbation_metrics.csv"
        ),
    )
    parser.add_argument(
        "--experiment3-regions",
        type=str,
        default=str(
            PROJECT
            / "results"
            / "experiment3"
            / "region_metrics.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(
            PROJECT
            / "results"
            / "experiment5"
            / "analysis"
        ),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=515)
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    experiment3_path = Path(args.experiment3_regions).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path)

    required = {
        "scene",
        "condition",
        "family",
        "strength",
        "stage",
        "region",
        "epe_mean",
        "bad3_fraction",
        "mol_heatmap_mean",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "baseline" not in set(data["condition"]):
        raise ValueError("Baseline condition is missing.")

    effects = paired_effects(data)
    effects = attach_natural_final_gap(
        effects,
        experiment3_path,
    )
    effects.to_csv(
        output_dir / "paired_perturbation_effects.csv",
        index=False,
    )

    scene_effects = scene_aggregate(effects)
    scene_effects.to_csv(
        output_dir / "scene_perturbation_effects.csv",
        index=False,
    )

    summary = summarize_conditions(
        scene_effects,
        repetitions=int(args.bootstrap_repetitions),
        seed=int(args.seed),
    )
    summary.to_csv(
        output_dir / "condition_effect_summary.csv",
        index=False,
    )

    final_stage = int(summary["stage"].max())

    all_valid_final = summary[
        (summary["stage"] == final_stage)
        & (summary["region"] == "all_valid")
    ].sort_values("delta_epe_mean", ascending=False)

    regional_final = summary[
        (summary["stage"] == final_stage)
        & summary["region"].isin(
            [
                "all_valid",
                "occluded",
                "visible",
                "motion_boundary",
                "non_boundary",
                "visible_boundary",
                "visible_non_boundary",
            ]
        )
    ].copy()

    all_valid_final.to_csv(
        output_dir / "final_stage_overall_condition_ranking.csv",
        index=False,
    )
    regional_final.to_csv(
        output_dir / "final_stage_regional_condition_effects.csv",
        index=False,
    )

    save_overall_condition_plot(
        summary,
        output_dir / "overall_delta_epe_by_condition.png",
    )
    save_natural_gap_fraction_plot(
        summary,
        output_dir / "natural_gap_fraction_reproduced.png",
    )
    save_family_dose_response(
        summary,
        output_dir,
    )
    save_uncertainty_response_plot(
        summary,
        output_dir / "uncertainty_response.png",
    )

    print("\nExperiment 5: Final-stage all-valid perturbation effects")
    print(
        all_valid_final[
            [
                "condition",
                "family",
                "strength_label",
                "scene_count",
                "delta_epe_mean",
                "delta_epe_ci95_low",
                "delta_epe_ci95_high",
                "delta_epe_wilcoxon_p",
                "delta_bad3_mean",
                "delta_mol_heatmap_mean",
                "natural_final_gap_mean",
                "natural_gap_fraction_reproduced",
                "sequence_spearman_with_natural_gap",
                "absolute_gap_difference_from_natural_mean",
            ]
        ].to_string(index=False)
    )

    print("\nExperiment 5: Strongest regional effects")
    print(
        regional_final.sort_values(
            "delta_epe_mean",
            ascending=False,
        )[
            [
                "condition",
                "region",
                "delta_epe_mean",
                "delta_epe_ci95_low",
                "delta_epe_ci95_high",
                "delta_mol_heatmap_mean",
                "natural_gap_fraction_reproduced",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )

    print("\nInterpretation:")
    print(
        "  Positive delta_epe means the intervention increased direct error "
        "relative to unmodified Clean."
    )
    print(
        "  natural_gap_fraction_reproduced = 1 means the condition matched "
        "the natural mean Clean-to-Final gap in magnitude."
    )
    print(
        "  This fraction does not prove that the condition caused the natural "
        "Final failure."
    )

    print(f"\nAnalysis written to: {output_dir}")


if __name__ == "__main__":
    main()
