#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def find_project_root() -> Path:
    here = Path(__file__).resolve()

    for candidate in here.parents:
        if (candidate / "src" / "SEA-RAFT").is_dir():
            return candidate

    raise RuntimeError(
        "Could not locate the project root containing src/SEA-RAFT."
    )


PROJECT = find_project_root()

PAIR_KEYS = [
    "scene",
    "source_frame",
    "target_frame",
    "stage",
    "stage_name",
]


def bootstrap_mean_ci(
    values: pd.Series,
    repetitions: int,
    seed: int,
) -> tuple[float, float]:
    values_array = values.dropna().to_numpy(dtype=float)

    if values_array.size == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)

    samples = rng.choice(
        values_array,
        size=(repetitions, values_array.size),
        replace=True,
    )

    means = samples.mean(axis=1)

    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def safe_wilcoxon(values: pd.Series) -> float:
    values_array = values.dropna().to_numpy(dtype=float)

    if values_array.size == 0:
        return float("nan")

    if np.allclose(values_array, 0.0):
        return 1.0

    result = wilcoxon(
        values_array,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto",
    )

    return float(result.pvalue)


def build_paired_table(data: pd.DataFrame) -> pd.DataFrame:
    required = {
        "rendering",
        "scene",
        "source_frame",
        "target_frame",
        "stage",
        "stage_name",
        "epe_mean",
        "bad3_fraction",
    }

    missing = required - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    renderings = set(data["rendering"].unique())

    if renderings != {"clean", "final"}:
        raise ValueError(
            f"Expected Clean and Final; found {sorted(renderings)}"
        )

    value_columns = [
        "epe_mean",
        "bad1_fraction",
        "bad3_fraction",
        "bad5_fraction",
    ]

    wide = data.pivot(
        index=PAIR_KEYS,
        columns="rendering",
        values=value_columns,
    )

    wide.columns = [
        f"{metric}_{rendering}"
        for metric, rendering in wide.columns
    ]

    paired = wide.reset_index()

    required_pairs = [
        "epe_mean_clean",
        "epe_mean_final",
        "bad3_fraction_clean",
        "bad3_fraction_final",
    ]

    if paired[required_pairs].isna().any().any():
        raise ValueError(
            "At least one Clean/Final pair is incomplete."
        )

    paired["epe_gap_final_minus_clean"] = (
        paired["epe_mean_final"]
        - paired["epe_mean_clean"]
    )

    paired["bad3_gap_final_minus_clean"] = (
        paired["bad3_fraction_final"]
        - paired["bad3_fraction_clean"]
    )

    paired["final_worse_epe"] = (
        paired["epe_gap_final_minus_clean"] > 0
    )

    return paired.sort_values(
        ["stage", "scene", "source_frame"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired Sintel Clean-versus-Final analysis."
    )

    parser.add_argument(
        "--input",
        default=str(
            PROJECT
            / "results"
            / "experiment1"
            / "refinement_metrics.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT
            / "results"
            / "experiment2"
        ),
    )

    parser.add_argument(
        "--bootstrap-repetitions",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=515,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
    )

    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = pd.read_csv(input_path)

    paired = build_paired_table(data)

    counts = paired.groupby("stage").size()

    if not (counts == 1041).all():
        raise ValueError(
            "Expected 1,041 matched pairs at every stage.\n"
            f"Observed:\n{counts}"
        )

    paired.to_csv(
        output_dir / "paired_clean_final_metrics.csv",
        index=False,
    )

    # Aggregate adjacent frame pairs within each Sintel sequence.
    scene_stage = (
        paired.groupby(
            ["scene", "stage", "stage_name"],
            as_index=False,
        )
        .agg(
            pair_count=(
                "epe_gap_final_minus_clean",
                "size",
            ),
            clean_epe_mean=(
                "epe_mean_clean",
                "mean",
            ),
            final_epe_mean=(
                "epe_mean_final",
                "mean",
            ),
            epe_gap_mean=(
                "epe_gap_final_minus_clean",
                "mean",
            ),
            bad3_gap_mean=(
                "bad3_gap_final_minus_clean",
                "mean",
            ),
            final_worse_fraction=(
                "final_worse_epe",
                "mean",
            ),
        )
    )

    scene_stage.to_csv(
        output_dir / "scene_stage_gap_summary.csv",
        index=False,
    )

    summary_rows = []

    for (stage, stage_name), frame_group in paired.groupby(
        ["stage", "stage_name"],
        sort=True,
    ):
        scene_group = scene_stage[
            scene_stage["stage"] == stage
        ]

        ci_low, ci_high = bootstrap_mean_ci(
            scene_group["epe_gap_mean"],
            repetitions=args.bootstrap_repetitions,
            seed=args.seed + int(stage),
        )

        summary_rows.append(
            {
                "stage": int(stage),
                "stage_name": stage_name,
                "frame_pair_count": len(frame_group),
                "scene_count": scene_group[
                    "scene"
                ].nunique(),
                "clean_epe_mean": frame_group[
                    "epe_mean_clean"
                ].mean(),
                "final_epe_mean": frame_group[
                    "epe_mean_final"
                ].mean(),
                "epe_gap_mean_frame_level": frame_group[
                    "epe_gap_final_minus_clean"
                ].mean(),
                "epe_gap_median_frame_level": frame_group[
                    "epe_gap_final_minus_clean"
                ].median(),
                "epe_gap_mean_scene_level": scene_group[
                    "epe_gap_mean"
                ].mean(),
                "epe_gap_scene_ci95_low": ci_low,
                "epe_gap_scene_ci95_high": ci_high,
                "scene_level_wilcoxon_p": safe_wilcoxon(
                    scene_group["epe_gap_mean"]
                ),
                "proportion_pairs_final_worse": frame_group[
                    "final_worse_epe"
                ].mean(),
                "bad3_gap_mean": frame_group[
                    "bad3_gap_final_minus_clean"
                ].mean(),
            }
        )

    stage_summary = pd.DataFrame(
        summary_rows
    ).sort_values("stage")

    stage_summary.to_csv(
        output_dir / "stage_gap_summary.csv",
        index=False,
    )

    # Measure whether refinement widens or narrows the gap
    # relative to the initial prediction.
    gap_wide = scene_stage.pivot(
        index="scene",
        columns="stage",
        values="epe_gap_mean",
    ).sort_index(axis=1)

    initial_stage = int(
        gap_wide.columns.min()
    )

    change_wide = gap_wide.subtract(
        gap_wide[initial_stage],
        axis=0,
    )

    change_wide.to_csv(
        output_dir
        / "scene_gap_change_from_initial.csv"
    )

    change_rows = []

    for stage in change_wide.columns:
        stage_values = change_wide[stage]

        ci_low, ci_high = bootstrap_mean_ci(
            stage_values,
            repetitions=args.bootstrap_repetitions,
            seed=args.seed + 100 + int(stage),
        )

        change_rows.append(
            {
                "stage": int(stage),
                "comparison": (
                    f"stage_{stage}_gap"
                    f"_minus_stage_{initial_stage}_gap"
                ),
                "scene_count": stage_values.notna().sum(),
                "mean_gap_change": stage_values.mean(),
                "median_gap_change": stage_values.median(),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "wilcoxon_p": safe_wilcoxon(
                    stage_values
                ),
            }
        )

    change_summary = pd.DataFrame(
        change_rows
    ).sort_values("stage")

    change_summary.to_csv(
        output_dir
        / "gap_change_from_initial_summary.csv",
        index=False,
    )

    # Save the most informative final-stage examples.
    final_stage = int(
        paired["stage"].max()
    )

    final_rows = paired[
        paired["stage"] == final_stage
    ]

    final_rows.nlargest(
        args.top_k,
        "epe_gap_final_minus_clean",
    ).to_csv(
        output_dir
        / "largest_final_minus_clean_gaps.csv",
        index=False,
    )

    final_rows.nsmallest(
        args.top_k,
        "epe_gap_final_minus_clean",
    ).to_csv(
        output_dir
        / "cases_where_final_outperformed_clean.csv",
        index=False,
    )

    # Plot the directly observed paired gap.
    figure, axis = plt.subplots(
        figsize=(7.5, 4.8)
    )

    x = stage_summary[
        "stage"
    ].to_numpy()

    y = stage_summary[
        "epe_gap_mean_scene_level"
    ].to_numpy()

    lower_error = (
        y
        - stage_summary[
            "epe_gap_scene_ci95_low"
        ].to_numpy()
    )

    upper_error = (
        stage_summary[
            "epe_gap_scene_ci95_high"
        ].to_numpy()
        - y
    )

    axis.errorbar(
        x,
        y,
        yerr=np.vstack(
            [lower_error, upper_error]
        ),
        marker="o",
        capsize=4,
    )

    axis.axhline(
        0.0,
        linewidth=1,
    )

    axis.set_xlabel(
        "Prediction stage (0 = initial regression)"
    )

    axis.set_ylabel(
        "Final EPE - Clean EPE"
    )

    axis.set_xticks(x)
    axis.grid(True, alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        output_dir
        / "paired_epe_gap_by_stage.png",
        dpi=180,
    )

    plt.close(figure)

    # Plot sequence-specific trajectories.
    figure, axis = plt.subplots(
        figsize=(7.5, 4.8)
    )

    for _, group in scene_stage.groupby(
        "scene",
        sort=False,
    ):
        group = group.sort_values("stage")

        axis.plot(
            group["stage"],
            group["epe_gap_mean"],
            alpha=0.25,
            linewidth=1,
        )

    mean_line = (
        scene_stage.groupby(
            "stage",
            as_index=False,
        )["epe_gap_mean"]
        .mean()
    )

    axis.plot(
        mean_line["stage"],
        mean_line["epe_gap_mean"],
        marker="o",
        linewidth=2.5,
        label="Mean across sequences",
    )

    axis.axhline(
        0.0,
        linewidth=1,
    )

    axis.set_xlabel(
        "Prediction stage (0 = initial regression)"
    )

    axis.set_ylabel(
        "Sequence-level Final EPE - Clean EPE"
    )

    axis.set_xticks(
        sorted(
            scene_stage["stage"].unique()
        )
    )

    axis.legend()
    axis.grid(True, alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        output_dir
        / "sequence_gap_trajectories.png",
        dpi=180,
    )

    plt.close(figure)

    # Plot percentage of matched pairs where Final is worse.
    figure, axis = plt.subplots(
        figsize=(7.5, 4.8)
    )

    values = (
        100.0
        * stage_summary[
            "proportion_pairs_final_worse"
        ]
    )

    axis.bar(
        stage_summary["stage"],
        values,
    )

    axis.set_xlabel(
        "Prediction stage (0 = initial regression)"
    )

    axis.set_ylabel(
        "Pairs where Final EPE is worse (%)"
    )

    axis.set_xticks(
        stage_summary["stage"]
    )

    axis.set_ylim(0, 100)
    axis.grid(True, axis="y", alpha=0.25)

    figure.tight_layout()

    figure.savefig(
        output_dir
        / "proportion_final_worse_by_stage.png",
        dpi=180,
    )

    plt.close(figure)

    print(
        "\nExperiment 2: "
        "Paired Clean-vs-Final summary"
    )

    print(
        stage_summary.to_string(
            index=False
        )
    )

    print(
        "\nChange in paired EPE gap "
        "relative to Stage 0"
    )

    print(
        change_summary.to_string(
            index=False
        )
    )

    print("\nInterpretation:")

    print(
        "  Positive EPE gap: "
        "Final is worse than matching Clean."
    )

    print(
        "  Positive gap change: "
        "refinement widened the gap."
    )

    print(
        "  Negative gap change: "
        "refinement narrowed the gap."
    )

    print(
        f"\nOutputs written to: "
        f"{output_dir}"
    )


if __name__ == "__main__":
    main()