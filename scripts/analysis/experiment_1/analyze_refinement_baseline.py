#!/usr/bin/env python3
"""
Here we analyze the experiment 1 SEA-RAFT refinement metrics

We produce the following output files:
  - stage_summary.csv
  - trajectory_summary.csv
  - trajectory_counts.csv
  - selected case lists
  - mean EPE and uncertainty plots
  - refinement delta histogram
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "src" / "SEA-RAFT").is_dir():
            return candidate
    raise RuntimeError("Could not locate project root containing src/SEA-RAFT.")


PROJECT = find_project_root()


def classify_trajectory(
    initial_epe: pd.Series,
    delta_epe: pd.Series,
    absolute_threshold: float,
    relative_threshold: float,
) -> pd.Series:
    threshold = np.maximum(
        absolute_threshold,
        relative_threshold * initial_epe.abs(),
    )

    return pd.Series(
        np.select(
            [
                delta_epe < -threshold,
                delta_epe > threshold,
            ],
            [
                "successful_correction",
                "harmful_refinement",
            ],
            default="stagnation",
        ),
        index=initial_epe.index,
    )


def save_stage_plot(
    summary: pd.DataFrame,
    value_column: str,
    ci_column: str,
    ylabel: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7.5, 4.8))

    for rendering, group in summary.groupby("rendering", sort=False):
        group = group.sort_values("stage")
        axis.errorbar(
            group["stage"],
            group[value_column],
            yerr=group[ci_column],
            marker="o",
            capsize=3,
            label=rendering,
        )

    axis.set_xlabel("Prediction stage (0 = initial regression)")
    axis.set_ylabel(ylabel)
    axis.set_xticks(sorted(summary["stage"].unique()))
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default=str(
            PROJECT / "results" / "experiment1" / "refinement_metrics.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT / "results" / "experiment1" / "analysis"),
    )
    parser.add_argument("--absolute-threshold", type=float, default=0.05)
    parser.add_argument("--relative-threshold", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path)

    required = {
        "rendering",
        "dataset_index",
        "scene",
        "source_frame",
        "stage",
        "epe_mean",
        "bad3_fraction",
        "uncertainty_log_scale_mean",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")

    duplicates = data.duplicated(
        subset=["rendering", "dataset_index", "stage"]
    ).sum()
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate rendering/index/stage rows.")

    if data.isna().any().any():
        nan_columns = data.columns[data.isna().any()].tolist()
        raise ValueError(f"NaN values found in columns: {nan_columns}")

    stage_count = int(data["stage"].max()) + 1
    expected_rows_per_pair = stage_count

    pair_counts = data.groupby(
        ["rendering", "dataset_index"]
    ).size()
    if not (pair_counts == expected_rows_per_pair).all():
        raise ValueError(
            "At least one image pair does not contain every prediction stage."
        )

    stage_summary = (
        data.groupby(["rendering", "stage", "stage_name"], as_index=False)
        .agg(
            n=("epe_mean", "size"),
            epe_mean=("epe_mean", "mean"),
            epe_std=("epe_mean", "std"),
            bad3_mean=("bad3_fraction", "mean"),
            uncertainty_mean=("uncertainty_log_scale_mean", "mean"),
            uncertainty_std=("uncertainty_log_scale_mean", "std"),
        )
    )

    stage_summary["epe_ci95"] = (
        1.96 * stage_summary["epe_std"] / np.sqrt(stage_summary["n"])
    )
    stage_summary["uncertainty_ci95"] = (
        1.96
        * stage_summary["uncertainty_std"]
        / np.sqrt(stage_summary["n"])
    )

    stage_summary.to_csv(
        output_dir / "stage_summary.csv",
        index=False,
    )

    key_columns = [
        "rendering",
        "dataset_index",
        "scene",
        "source_frame",
        "target_frame",
    ]

    epe_wide = data.pivot(
        index=key_columns,
        columns="stage",
        values="epe_mean",
    )
    uncertainty_wide = data.pivot(
        index=key_columns,
        columns="stage",
        values="uncertainty_log_scale_mean",
    )

    initial_stage = int(data["stage"].min())
    final_stage = int(data["stage"].max())

    trajectories = pd.DataFrame(index=epe_wide.index)
    trajectories["initial_epe"] = epe_wide[initial_stage]
    trajectories["final_epe"] = epe_wide[final_stage]
    trajectories["delta_epe"] = (
        trajectories["final_epe"] - trajectories["initial_epe"]
    )
    trajectories["relative_delta_epe"] = (
        trajectories["delta_epe"]
        / trajectories["initial_epe"].clip(lower=1e-8)
    )
    trajectories["initial_uncertainty"] = uncertainty_wide[initial_stage]
    trajectories["final_uncertainty"] = uncertainty_wide[final_stage]
    trajectories["delta_uncertainty"] = (
        trajectories["final_uncertainty"]
        - trajectories["initial_uncertainty"]
    )

    trajectories["trajectory_class"] = classify_trajectory(
        initial_epe=trajectories["initial_epe"],
        delta_epe=trajectories["delta_epe"],
        absolute_threshold=float(args.absolute_threshold),
        relative_threshold=float(args.relative_threshold),
    )

    trajectories = trajectories.reset_index()
    trajectories.to_csv(
        output_dir / "trajectory_summary.csv",
        index=False,
    )

    trajectory_counts = (
        trajectories.groupby(
            ["rendering", "trajectory_class"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "count"})
    )
    totals = trajectory_counts.groupby("rendering")["count"].transform("sum")
    trajectory_counts["fraction"] = trajectory_counts["count"] / totals
    trajectory_counts.to_csv(
        output_dir / "trajectory_counts.csv",
        index=False,
    )

    for rendering, group in trajectories.groupby("rendering"):
        group.nlargest(args.top_k, "delta_epe").to_csv(
            output_dir / f"{rendering}_most_harmful_refinement.csv",
            index=False,
        )
        group.nsmallest(args.top_k, "delta_epe").to_csv(
            output_dir / f"{rendering}_best_corrections.csv",
            index=False,
        )
        group.nlargest(args.top_k, "final_epe").to_csv(
            output_dir / f"{rendering}_highest_final_error.csv",
            index=False,
        )

        high_error_cutoff = group["final_epe"].quantile(0.75)
        candidate_confident_failures = (
            group[group["final_epe"] >= high_error_cutoff]
            .sort_values(
                ["delta_uncertainty", "final_epe"],
                ascending=[True, False],
            )
            .head(args.top_k)
        )
        candidate_confident_failures.to_csv(
            output_dir / f"{rendering}_candidate_confident_failures.csv",
            index=False,
        )

    save_stage_plot(
        summary=stage_summary,
        value_column="epe_mean",
        ci_column="epe_ci95",
        ylabel="Mean endpoint error",
        output_path=output_dir / "mean_epe_by_stage.png",
    )

    save_stage_plot(
        summary=stage_summary,
        value_column="uncertainty_mean",
        ci_column="uncertainty_ci95",
        ylabel="Mean SEA-RAFT uncertainty log-scale score",
        output_path=output_dir / "mean_uncertainty_by_stage.png",
    )

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for rendering, group in trajectories.groupby("rendering", sort=False):
        axis.hist(
            group["delta_epe"],
            bins=50,
            alpha=0.55,
            label=rendering,
        )
    axis.axvline(0.0, linewidth=1)
    axis.set_xlabel("Final EPE - initial EPE")
    axis.set_ylabel("Image-pair count")
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        output_dir / "refinement_delta_histogram.png",
        dpi=180,
    )
    plt.close(figure)

    print("\nStage-level means")
    print(
        stage_summary[
            [
                "rendering",
                "stage",
                "stage_name",
                "n",
                "epe_mean",
                "uncertainty_mean",
            ]
        ].to_string(index=False)
    )

    print("\nTrajectory counts")
    print(trajectory_counts.to_string(index=False))

    # Validate final-stage results against the previously reproduced baseline (what the researchers of the original paper had)
    expected = {
        "clean": 1.277411,
        "final": 3.708765,
    }
    tolerance = 0.01

    print("\nFinal-stage baseline validation")
    for rendering, expected_value in expected.items():
        matching = stage_summary[
            (stage_summary["rendering"] == rendering)
            & (stage_summary["stage"] == final_stage)
        ]
        if matching.empty:
            print(f"{rendering}: not present")
            continue

        observed = float(matching.iloc[0]["epe_mean"])
        difference = observed - expected_value
        status = "PASS" if abs(difference) <= tolerance else "CHECK"
        print(
            f"{rendering}: observed={observed:.6f}, "
            f"expected={expected_value:.6f}, "
            f"difference={difference:+.6f} [{status}]"
        )

    print(f"\nAnalysis written to: {output_dir}")


if __name__ == "__main__":
    main()
