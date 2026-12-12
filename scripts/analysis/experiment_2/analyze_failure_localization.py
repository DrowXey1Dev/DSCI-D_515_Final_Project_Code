#!/usr/bin/env python3
"""
Here we analyze experiment 2 spatial and regional failure-localization metrics

Our primary outputs will be:
- Final-minus-Clean EPE gap within each independently defined region.
- Whether occluded regions have a larger gap than visible regions.
- Whether ground-truth motion-boundary regions have a larger gap than
  non-boundary regions.
- How those regional effects evolve from initialization through refinement.

Inferential summaries aggregate adjacent frame pairs within Sintel sequences,
then bootstrap and test across sequences.
"""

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


def summarize_regions(
    data: pd.DataFrame,
    *,
    bootstrap_repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_rows = data[
        (data["pixel_count"] > 0)
        & data["epe_gap_final_minus_clean"].notna()
    ].copy()

    scene_region = (
        valid_rows.groupby(
            ["scene", "stage", "stage_name", "region"],
            as_index=False,
        )
        .agg(
            frame_pair_count=("epe_gap_final_minus_clean", "size"),
            pixel_fraction_mean=("region_fraction_of_valid", "mean"),
            clean_epe_mean=("epe_clean_mean", "mean"),
            final_epe_mean=("epe_final_mean", "mean"),
            epe_gap_mean=("epe_gap_final_minus_clean", "mean"),
            bad3_gap_mean=("bad3_gap_final_minus_clean", "mean"),
            fraction_pixels_final_worse=(
                "fraction_pixels_final_worse",
                "mean",
            ),
        )
    )

    rows: list[dict[str, float | int | str]] = []

    for (stage, stage_name, region), frame_group in valid_rows.groupby(
        ["stage", "stage_name", "region"],
        sort=True,
    ):
        scene_group = scene_region[
            (scene_region["stage"] == stage)
            & (scene_region["region"] == region)
        ]

        ci_low, ci_high = bootstrap_mean_ci(
            scene_group["epe_gap_mean"],
            repetitions=bootstrap_repetitions,
            seed=seed + int(stage) * 100 + sum(ord(c) for c in str(region)),
        )

        rows.append(
            {
                "stage": int(stage),
                "stage_name": str(stage_name),
                "region": str(region),
                "frame_pair_count": int(len(frame_group)),
                "scene_count": int(scene_group["scene"].nunique()),
                "pixel_fraction_mean": float(
                    frame_group["region_fraction_of_valid"].mean()
                ),
                "clean_epe_mean_frame_level": float(
                    frame_group["epe_clean_mean"].mean()
                ),
                "final_epe_mean_frame_level": float(
                    frame_group["epe_final_mean"].mean()
                ),
                "epe_gap_mean_frame_level": float(
                    frame_group["epe_gap_final_minus_clean"].mean()
                ),
                "epe_gap_median_frame_level": float(
                    frame_group["epe_gap_final_minus_clean"].median()
                ),
                "epe_gap_mean_scene_level": float(
                    scene_group["epe_gap_mean"].mean()
                ),
                "epe_gap_scene_ci95_low": ci_low,
                "epe_gap_scene_ci95_high": ci_high,
                "scene_level_wilcoxon_p": safe_wilcoxon(
                    scene_group["epe_gap_mean"]
                ),
                "bad3_gap_mean_frame_level": float(
                    frame_group["bad3_gap_final_minus_clean"].mean()
                ),
                "fraction_pixels_final_worse": float(
                    frame_group["fraction_pixels_final_worse"].mean()
                ),
            }
        )

    summary = pd.DataFrame(rows).sort_values(["stage", "region"])
    return summary, scene_region


def contrast_summary(
    scene_region: pd.DataFrame,
    *,
    bootstrap_repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    contrasts = {
        "occluded_minus_visible": ("occluded", "visible"),
        "boundary_minus_non_boundary": (
            "motion_boundary",
            "non_boundary",
        ),
        "visible_boundary_minus_visible_non_boundary": (
            "visible_boundary",
            "visible_non_boundary",
        ),
        "occluded_boundary_minus_occluded_non_boundary": (
            "occluded_boundary",
            "occluded_non_boundary",
        ),
    }

    gap_wide = scene_region.pivot(
        index=["scene", "stage", "stage_name"],
        columns="region",
        values="epe_gap_mean",
    ).reset_index()

    rows: list[dict[str, float | int | str]] = []
    contrast_tables: list[pd.DataFrame] = []

    for contrast_name, (region_a, region_b) in contrasts.items():
        if region_a not in gap_wide.columns or region_b not in gap_wide.columns:
            continue

        table = gap_wide[
            ["scene", "stage", "stage_name", region_a, region_b]
        ].copy()
        table["contrast"] = contrast_name
        table["region_a"] = region_a
        table["region_b"] = region_b
        table["contrast_value"] = table[region_a] - table[region_b]
        contrast_tables.append(table)

        for (stage, stage_name), group in table.groupby(
            ["stage", "stage_name"],
            sort=True,
        ):
            values = group["contrast_value"].dropna()
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                repetitions=bootstrap_repetitions,
                seed=seed
                + int(stage) * 100
                + sum(ord(c) for c in contrast_name),
            )

            rows.append(
                {
                    "stage": int(stage),
                    "stage_name": str(stage_name),
                    "contrast": contrast_name,
                    "region_a": region_a,
                    "region_b": region_b,
                    "scene_count": int(values.size),
                    "mean_contrast": float(values.mean()),
                    "median_contrast": float(values.median()),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "wilcoxon_p": safe_wilcoxon(values),
                }
            )

    summary = pd.DataFrame(rows).sort_values(["stage", "contrast"])
    detail = (
        pd.concat(contrast_tables, ignore_index=True)
        if contrast_tables
        else pd.DataFrame()
    )
    return summary, detail


def save_region_stage_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    selected_regions = [
        "all_valid",
        "occluded",
        "visible",
        "motion_boundary",
        "non_boundary",
    ]

    figure, axis = plt.subplots(figsize=(8.2, 5.2))

    for region in selected_regions:
        group = summary[summary["region"] == region].sort_values("stage")
        if group.empty:
            continue

        axis.plot(
            group["stage"],
            group["epe_gap_mean_scene_level"],
            marker="o",
            label=region.replace("_", " "),
        )

    axis.axhline(0.0, linewidth=1)
    axis.set_xlabel("Prediction stage (0 = initial regression)")
    axis.set_ylabel("Final EPE - Clean EPE")
    axis.set_xticks(sorted(summary["stage"].unique()))
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_final_region_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    final_stage = int(summary["stage"].max())
    selected = summary[
        (summary["stage"] == final_stage)
        & summary["region"].isin(
            [
                "all_valid",
                "occluded",
                "visible",
                "motion_boundary",
                "non_boundary",
                "occluded_boundary",
                "visible_boundary",
            ]
        )
    ].copy()

    selected = selected.sort_values(
        "epe_gap_mean_scene_level",
        ascending=False,
    )

    figure, axis = plt.subplots(figsize=(9.0, 5.2))

    y = selected["epe_gap_mean_scene_level"].to_numpy()
    lower = y - selected["epe_gap_scene_ci95_low"].to_numpy()
    upper = selected["epe_gap_scene_ci95_high"].to_numpy() - y

    axis.bar(
        selected["region"].str.replace("_", " "),
        y,
        yerr=np.vstack([lower, upper]),
        capsize=3,
    )

    axis.axhline(0.0, linewidth=1)
    axis.set_ylabel("Final EPE - Clean EPE")
    axis.tick_params(axis="x", rotation=35)
    axis.grid(True, axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Experiment 3 regional failure localization."
    )
    parser.add_argument(
        "--input",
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
            / "experiment3"
            / "analysis"
        ),
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=515)
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_path)

    required = {
        "scene",
        "stage",
        "stage_name",
        "region",
        "pixel_count",
        "region_fraction_of_valid",
        "epe_clean_mean",
        "epe_final_mean",
        "epe_gap_final_minus_clean",
        "bad3_gap_final_minus_clean",
        "fraction_pixels_final_worse",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    summary, scene_region = summarize_regions(
        data,
        bootstrap_repetitions=int(args.bootstrap_repetitions),
        seed=int(args.seed),
    )
    summary.to_csv(
        output_dir / "region_gap_summary.csv",
        index=False,
    )
    scene_region.to_csv(
        output_dir / "scene_region_gap_summary.csv",
        index=False,
    )

    contrasts, contrast_detail = contrast_summary(
        scene_region,
        bootstrap_repetitions=int(args.bootstrap_repetitions),
        seed=int(args.seed),
    )
    contrasts.to_csv(
        output_dir / "region_contrast_summary.csv",
        index=False,
    )
    contrast_detail.to_csv(
        output_dir / "scene_region_contrasts.csv",
        index=False,
    )

    save_region_stage_plot(
        summary,
        output_dir / "regional_gap_by_stage.png",
    )
    save_final_region_plot(
        summary,
        output_dir / "final_stage_regional_gap.png",
    )

    final_stage = int(summary["stage"].max())

    print("\nExperiment 3: Final-stage regional gaps")
    print(
        summary[summary["stage"] == final_stage][
            [
                "region",
                "frame_pair_count",
                "scene_count",
                "pixel_fraction_mean",
                "clean_epe_mean_frame_level",
                "final_epe_mean_frame_level",
                "epe_gap_mean_frame_level",
                "epe_gap_mean_scene_level",
                "epe_gap_scene_ci95_low",
                "epe_gap_scene_ci95_high",
                "scene_level_wilcoxon_p",
            ]
        ]
        .sort_values("epe_gap_mean_scene_level", ascending=False)
        .to_string(index=False)
    )

    print("\nExperiment 3: Regional contrasts by stage")
    print(contrasts.to_string(index=False))

    print("\nInterpretation:")
    print(
        "  Positive regional gap: Final has higher EPE than Clean in that region."
    )
    print(
        "  Positive contrast: region A has a larger Final-specific gap than region B."
    )

    print(f"\nAnalysis written to: {output_dir}")


if __name__ == "__main__":
    main()
