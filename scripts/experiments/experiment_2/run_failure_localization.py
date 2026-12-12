#!/usr/bin/env python3
"""
This is experiment 2. Here we do spatial and regional localization of SEA-RAFT failures

We run the released SEA-RAFTs checkpoint on paired MPI-Sintel Clean and Final
frame pairs. For every prediction stage, we compute direct ground-truth error
inside regions defined independently of the model:

- all valid pixels
- occluded / visible pixels
- ground-truth motion-boundary / non-boundary pixels
- intersections of visibility and boundary status

We also save detailed visualizations for the image pairs with the largest
Final-minus-Clean final-stage EPE gaps identified in Experiment 1.

Again, the upstream SEA-RAFT repository is imported but not modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "src" / "SEA-RAFT").is_dir():
            return candidate
    raise RuntimeError("Could not locate project root containing src/SEA-RAFT.")


PROJECT = find_project_root()
SEA_RAFT = PROJECT / "src" / "SEA-RAFT"
SEA_RAFT_CORE = SEA_RAFT / "core"
SINTEL_ROOT = SEA_RAFT / "datasets" / "Sintel"

sys.path.insert(0, str(SEA_RAFT))
sys.path.insert(0, str(SEA_RAFT_CORE))
os.chdir(SEA_RAFT)


def apply_project_compatibility_patch() -> None:
    candidates = [
        PROJECT / "scripts" / "searaft_compat.py",
        PROJECT / "scripts" / "reproduction" / "searaft_compat.py",
    ]

    compat_path = next((path for path in candidates if path.is_file()), None)

    if compat_path is None:
        searched = "\n".join(f"  - {path}" for path in candidates)
        raise FileNotFoundError(
            "Could not find searaft_compat.py. Searched:\n" + searched
        )

    spec = importlib.util.spec_from_file_location("searaft_compat", compat_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import compatibility module: {compat_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    patch = getattr(module, "apply_numpy_flo_compatibility_patch", None)
    if patch is None:
        raise AttributeError(
            f"{compat_path} does not define "
            "apply_numpy_flo_compatibility_patch()."
        )

    patch()


apply_project_compatibility_patch()

import datasets as searaft_datasets  # type: ignore  # noqa: E402
from config.parser import parse_args  # type: ignore  # noqa: E402
from raft import RAFT  # type: ignore  # noqa: E402
from utils import flow_viz  # type: ignore  # noqa: E402
from utils.utils import load_ckpt  # type: ignore  # noqa: E402


class PairedSintelDataset(Dataset):
    """Match Clean and Final samples by scene and frame names."""

    def __init__(self) -> None:
        self.clean = searaft_datasets.MpiSintel(
            split="training",
            dstype="clean",
            root=str(SINTEL_ROOT),
        )

        self.final = searaft_datasets.MpiSintel(
            split="training",
            dstype="final",
            root=str(SINTEL_ROOT),
        )

        self.clean_index_by_key = self._build_index(self.clean)
        self.final_index_by_key = self._build_index(self.final)

        clean_keys = set(self.clean_index_by_key)
        final_keys = set(self.final_index_by_key)

        if clean_keys != final_keys:
            missing_from_final = sorted(clean_keys - final_keys)
            missing_from_clean = sorted(final_keys - clean_keys)

            raise RuntimeError(
                "Clean and Final do not contain identical frame pairs.\n"
                f"Missing from Final: {missing_from_final[:5]}\n"
                f"Missing from Clean: {missing_from_clean[:5]}"
            )

        self.pairs = sorted(clean_keys)

        print(
            f"Matched {len(self.pairs)} Clean/Final frame pairs "
            "by scene and frame name."
        )

    @staticmethod
    def _key_from_dataset(
        dataset,
        index: int,
    ) -> tuple[str, str, str]:
        scene = str(dataset.extra_info[index][0])
        source_path, target_path = dataset.image_list[index]

        return (
            scene,
            Path(source_path).name,
            Path(target_path).name,
        )

    def _build_index(
        self,
        dataset,
    ) -> dict[tuple[str, str, str], int]:
        index_by_key: dict[tuple[str, str, str], int] = {}

        for index in range(len(dataset)):
            key = self._key_from_dataset(dataset, index)

            if key in index_by_key:
                raise RuntimeError(
                    f"Duplicate Sintel frame-pair key: {key}"
                )

            index_by_key[key] = index

        return index_by_key

    def __len__(self) -> int:
        return len(self.pairs)

    def key_for_index(
        self,
        index: int,
    ) -> tuple[str, str, str]:
        return self.pairs[index]

    def _load_occlusion_mask(
        self,
        scene: str,
        source_frame: str,
    ) -> torch.Tensor:
        path = (
            SINTEL_ROOT
            / "training"
            / "occlusions"
            / scene
            / source_frame
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Sintel occlusion mask: {path}"
            )

        array = np.asarray(Image.open(path))

        if array.ndim == 3:
            array = array[..., 0]

        return torch.from_numpy(
            (array > 0).astype(np.uint8)
        )

    def __getitem__(self, index: int):
        key = self.pairs[index]

        clean_index = self.clean_index_by_key[key]
        final_index = self.final_index_by_key[key]

        (
            clean_image1,
            clean_image2,
            clean_flow,
            clean_valid,
        ) = self.clean.fetch(clean_index)

        (
            final_image1,
            final_image2,
            final_flow,
            final_valid,
        ) = self.final.fetch(final_index)

        if clean_flow.shape != final_flow.shape:
            raise RuntimeError(
                f"Flow-shape mismatch for pair {key}"
            )

        scene, source_frame, _ = key

        occlusion = self._load_occlusion_mask(
            scene,
            source_frame,
        )

        valid = torch.minimum(
            clean_valid,
            final_valid,
        )

        return (
            index,
            clean_image1,
            clean_image2,
            final_image1,
            final_image2,
            clean_flow,
            valid,
            occlusion,
        )

def all_stage_predictions(
    model: torch.nn.Module,
    args: argparse.Namespace,
    image1: torch.Tensor,
    image2: torch.Tensor,
) -> list[torch.Tensor]:
    """Return every SEA-RAFT flow stage at the original input resolution."""

    scale_up = 2 ** int(args.scale)
    scale_down = 0.5 ** int(args.scale)

    if scale_up != 1:
        image1_model = F.interpolate(
            image1,
            scale_factor=scale_up,
            mode="bilinear",
            align_corners=False,
        )
        image2_model = F.interpolate(
            image2,
            scale_factor=scale_up,
            mode="bilinear",
            align_corners=False,
        )
    else:
        image1_model = image1
        image2_model = image2

    output = model(
        image1_model,
        image2_model,
        iters=int(args.iters),
        test_mode=True,
    )

    flows = list(output["flow"])

    expected_stages = int(args.iters) + 1
    if len(flows) != expected_stages:
        raise RuntimeError(
            f"Expected {expected_stages} flow stages, found {len(flows)}."
        )

    if scale_down != 1:
        flows = [
            F.interpolate(
                flow,
                scale_factor=scale_down,
                mode="bilinear",
                align_corners=False,
            )
            * scale_down
            for flow in flows
        ]

    return flows


def ground_truth_motion_boundary(
    flow: torch.Tensor,
    *,
    threshold: float,
    dilation_radius: int,
) -> torch.Tensor:
    """
    Derive a motion-boundary mask from discontinuities in ground-truth flow.

    A pixel is marked as a raw boundary when the Euclidean difference between
    neighboring flow vectors is at least `threshold` pixels. The mask is then
    dilated so the analysis includes a neighborhood around the discontinuity.

    This is an explicit operational definition created for this experiment, not
    an official Sintel annotation. Sensitivity to threshold/radius can be tested
    later.
    """

    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"Expected flow [B,2,H,W], got {tuple(flow.shape)}")

    horizontal_difference = torch.linalg.vector_norm(
        flow[:, :, :, 1:] - flow[:, :, :, :-1],
        dim=1,
    )
    vertical_difference = torch.linalg.vector_norm(
        flow[:, :, 1:, :] - flow[:, :, :-1, :],
        dim=1,
    )

    horizontal_left = F.pad(horizontal_difference, (0, 1, 0, 0))
    horizontal_right = F.pad(horizontal_difference, (1, 0, 0, 0))
    vertical_top = F.pad(vertical_difference, (0, 0, 0, 1))
    vertical_bottom = F.pad(vertical_difference, (0, 0, 1, 0))

    gradient = torch.maximum(
        torch.maximum(horizontal_left, horizontal_right),
        torch.maximum(vertical_top, vertical_bottom),
    )

    boundary = gradient >= float(threshold)

    if dilation_radius > 0:
        kernel_size = 2 * int(dilation_radius) + 1
        boundary = (
            F.max_pool2d(
                boundary.float().unsqueeze(1),
                kernel_size=kernel_size,
                stride=1,
                padding=int(dilation_radius),
            )
            .squeeze(1)
            .bool()
        )

    return boundary


def region_masks(
    valid: torch.Tensor,
    occluded: torch.Tensor,
    boundary: torch.Tensor,
) -> dict[str, torch.Tensor]:
    valid_mask = valid > 0.5
    occluded_mask = occluded.bool() & valid_mask
    visible_mask = (~occluded.bool()) & valid_mask
    boundary_mask = boundary.bool() & valid_mask
    non_boundary_mask = (~boundary.bool()) & valid_mask

    return {
        "all_valid": valid_mask,
        "occluded": occluded_mask,
        "visible": visible_mask,
        "motion_boundary": boundary_mask,
        "non_boundary": non_boundary_mask,
        "occluded_boundary": occluded_mask & boundary_mask,
        "occluded_non_boundary": occluded_mask & non_boundary_mask,
        "visible_boundary": visible_mask & boundary_mask,
        "visible_non_boundary": visible_mask & non_boundary_mask,
    }


def masked_summary(
    values: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[list[int], list[float]]:
    counts: list[int] = []
    means: list[float] = []

    for sample_values, sample_mask in zip(values, mask):
        count = int(sample_mask.sum().item())
        counts.append(count)

        if count == 0:
            means.append(float("nan"))
        else:
            means.append(float(sample_values[sample_mask].mean().item()))

    return counts, means


def safe_filename(scene: str, source_frame: str) -> str:
    return f"{scene}__{Path(source_frame).stem}".replace("/", "_")


def image_tensor_to_numpy(image: torch.Tensor) -> np.ndarray:
    array = (
        image.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )
    return np.clip(array / 255.0, 0.0, 1.0)


def save_case_visualization(
    *,
    output_path: Path,
    scene: str,
    source_frame: str,
    clean_image1: torch.Tensor,
    final_image1: torch.Tensor,
    flow_gt: torch.Tensor,
    epe_clean: torch.Tensor,
    epe_final: torch.Tensor,
    occlusion: torch.Tensor,
    boundary: torch.Tensor,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    clean_array = image_tensor_to_numpy(clean_image1)
    final_array = image_tensor_to_numpy(final_image1)

    flow_array = (
        flow_gt.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )
    flow_image = flow_viz.flow_to_image(flow_array)

    clean_error = epe_clean.detach().cpu().numpy()
    final_error = epe_final.detach().cpu().numpy()
    error_gap = final_error - clean_error

    error_limit = float(
        max(
            np.quantile(clean_error, 0.99),
            np.quantile(final_error, 0.99),
            1e-6,
        )
    )
    gap_limit = float(max(np.quantile(np.abs(error_gap), 0.99), 1e-6))

    figure, axes = plt.subplots(2, 4, figsize=(16, 8))

    axes[0, 0].imshow(clean_array)
    axes[0, 0].set_title("Clean source")

    axes[0, 1].imshow(final_array)
    axes[0, 1].set_title("Final source")

    axes[0, 2].imshow(flow_image)
    axes[0, 2].set_title("Ground-truth flow")

    axes[0, 3].imshow(occlusion.detach().cpu().numpy())
    axes[0, 3].set_title("Sintel occlusion mask")

    axes[1, 0].imshow(clean_error, vmin=0.0, vmax=error_limit)
    axes[1, 0].set_title("Clean EPE")

    axes[1, 1].imshow(final_error, vmin=0.0, vmax=error_limit)
    axes[1, 1].set_title("Final EPE")

    axes[1, 2].imshow(
        error_gap,
        vmin=-gap_limit,
        vmax=gap_limit,
    )
    axes[1, 2].set_title("Final EPE - Clean EPE")

    axes[1, 3].imshow(boundary.detach().cpu().numpy())
    axes[1, 3].set_title("Derived motion boundary")

    for axis in axes.flat:
        axis.axis("off")

    figure.suptitle(f"{scene}: {source_frame}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def selected_case_keys(
    paired_metrics_path: Path,
    *,
    top_k: int,
) -> tuple[set[tuple[str, str, str]], "Any"]:
    import pandas as pd

    if not paired_metrics_path.is_file():
        raise FileNotFoundError(
            f"Experiment 2 paired metrics not found: {paired_metrics_path}"
        )

    paired = pd.read_csv(paired_metrics_path)
    final_stage = int(paired["stage"].max())

    selected = (
        paired[paired["stage"] == final_stage]
        .nlargest(int(top_k), "epe_gap_final_minus_clean")
        .copy()
    )

    keys = {
        (
            str(row.scene),
            str(row.source_frame),
            str(row.target_frame),
        )
        for row in selected.itertuples(index=False)
    }

    return keys, selected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(
            command,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        return f"Unavailable: {exc}"


FIELDNAMES = [
    "dataset_index",
    "scene",
    "source_frame",
    "target_frame",
    "stage",
    "stage_name",
    "region",
    "pixel_count",
    "region_fraction_of_valid",
    "epe_clean_mean",
    "epe_final_mean",
    "epe_gap_final_minus_clean",
    "bad3_clean_fraction",
    "bad3_final_fraction",
    "bad3_gap_final_minus_clean",
    "fraction_pixels_final_worse",
]


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")

    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(output_path)


@torch.inference_mode()
def run_experiment(
    model: torch.nn.Module,
    args: argparse.Namespace,
    *,
    device: torch.device,
    selected_keys: set[tuple[str, str, str]],
    visualization_dir: Path,
) -> list[dict[str, Any]]:
    dataset = PairedSintelDataset()

    if args.limit is not None:
        count = min(int(args.limit), len(dataset))
        loader_dataset: Dataset = Subset(dataset, range(count))
    else:
        loader_dataset = dataset

    loader = DataLoader(
        loader_dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=False,
        drop_last=False,
    )

    rows: list[dict[str, Any]] = []

    progress = tqdm(
        loader,
        total=len(loader),
        desc="Experiment 3",
        unit="batch",
        dynamic_ncols=True,
    )

    for (
        indices,
        clean_image1,
        clean_image2,
        final_image1,
        final_image2,
        flow_gt,
        valid,
        occlusion,
    ) in progress:
        clean_image1 = clean_image1.to(device, non_blocking=True)
        clean_image2 = clean_image2.to(device, non_blocking=True)
        final_image1 = final_image1.to(device, non_blocking=True)
        final_image2 = final_image2.to(device, non_blocking=True)
        flow_gt = flow_gt.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        occlusion = occlusion.to(device, non_blocking=True)

        clean_flows = all_stage_predictions(
            model,
            args,
            clean_image1,
            clean_image2,
        )
        final_flows = all_stage_predictions(
            model,
            args,
            final_image1,
            final_image2,
        )

        boundary = ground_truth_motion_boundary(
            flow_gt,
            threshold=float(args.boundary_threshold),
            dilation_radius=int(args.boundary_radius),
        )

        masks = region_masks(valid, occlusion, boundary)
        valid_counts = masks["all_valid"].sum(dim=(1, 2)).clamp_min(1)

        for stage, (clean_flow, final_flow) in enumerate(
            zip(clean_flows, final_flows)
        ):
            clean_epe = torch.linalg.vector_norm(
                clean_flow - flow_gt,
                dim=1,
            )
            final_epe = torch.linalg.vector_norm(
                final_flow - flow_gt,
                dim=1,
            )
            epe_gap = final_epe - clean_epe

            clean_bad3 = (clean_epe > 3.0).float()
            final_bad3 = (final_epe > 3.0).float()
            final_worse = (epe_gap > 0.0).float()

            for region_name, mask in masks.items():
                counts, clean_means = masked_summary(clean_epe, mask)
                _, final_means = masked_summary(final_epe, mask)
                _, gap_means = masked_summary(epe_gap, mask)
                _, clean_bad3_means = masked_summary(clean_bad3, mask)
                _, final_bad3_means = masked_summary(final_bad3, mask)
                _, worse_fractions = masked_summary(final_worse, mask)

                for batch_position, dataset_index_value in enumerate(
                    indices.tolist()
                ):
                    dataset_index = int(dataset_index_value)
                    scene, source_frame, target_frame = dataset.key_for_index(
                        dataset_index
                    )
                    count = counts[batch_position]

                    rows.append(
                        {
                            "dataset_index": dataset_index,
                            "scene": scene,
                            "source_frame": source_frame,
                            "target_frame": target_frame,
                            "stage": stage,
                            "stage_name": (
                                "initial"
                                if stage == 0
                                else f"refinement_{stage}"
                            ),
                            "region": region_name,
                            "pixel_count": count,
                            "region_fraction_of_valid": (
                                float(count / int(valid_counts[batch_position].item()))
                            ),
                            "epe_clean_mean": clean_means[batch_position],
                            "epe_final_mean": final_means[batch_position],
                            "epe_gap_final_minus_clean": gap_means[batch_position],
                            "bad3_clean_fraction": clean_bad3_means[batch_position],
                            "bad3_final_fraction": final_bad3_means[batch_position],
                            "bad3_gap_final_minus_clean": (
                                final_bad3_means[batch_position]
                                - clean_bad3_means[batch_position]
                            ),
                            "fraction_pixels_final_worse": worse_fractions[
                                batch_position
                            ],
                        }
                    )

            if stage == int(args.iters):
                for batch_position, dataset_index_value in enumerate(
                    indices.tolist()
                ):
                    dataset_index = int(dataset_index_value)
                    key = dataset.key_for_index(dataset_index)

                    if key not in selected_keys:
                        continue

                    scene, source_frame, _ = key
                    output_path = (
                        visualization_dir
                        / f"{safe_filename(scene, source_frame)}.png"
                    )

                    save_case_visualization(
                        output_path=output_path,
                        scene=scene,
                        source_frame=source_frame,
                        clean_image1=clean_image1[batch_position],
                        final_image1=final_image1[batch_position],
                        flow_gt=flow_gt[batch_position],
                        epe_clean=clean_epe[batch_position],
                        epe_final=final_epe[batch_position],
                        occlusion=occlusion[batch_position],
                        boundary=boundary[batch_position],
                    )

        final_rows = [
            row
            for row in rows
            if row["stage"] == int(args.iters)
            and row["region"] == "all_valid"
        ]
        if final_rows:
            progress.set_postfix(
                gap=f"{np.nanmean([row['epe_gap_final_minus_clean'] for row in final_rows]):.4f}"
            )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 3 spatial/regional SEA-RAFT failure localization."
    )
    parser.add_argument("--cfg", required=True, type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--boundary-threshold",
        type=float,
        default=1.0,
        help=(
            "Neighboring ground-truth flow-vector difference, in pixels, "
            "used to define a raw motion boundary."
        ),
    )
    parser.add_argument(
        "--boundary-radius",
        type=int,
        default=2,
        help="Pixel radius used to dilate the raw ground-truth motion boundary.",
    )
    parser.add_argument("--top-k-visualizations", type=int, default=25)
    parser.add_argument(
        "--paired-metrics",
        type=str,
        default=str(
            PROJECT
            / "results"
            / "experiment2"
            / "paired_clean_final_metrics.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(
            PROJECT
            / "results"
            / "experiment3"
            / "region_metrics.csv"
        ),
    )
    args = parse_args(parser)

    output_path = Path(args.output).expanduser().resolve()
    checkpoint_path = Path(args.model).expanduser().resolve()
    config_path = Path(args.cfg).expanduser().resolve()
    paired_metrics_path = Path(args.paired_metrics).expanduser().resolve()
    visualization_dir = output_path.parent / "visualizations"

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a CUDA/HIP GPU.")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    selected_keys, selected_table = selected_case_keys(
        paired_metrics_path,
        top_k=int(args.top_k_visualizations),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_table.to_csv(
        output_path.parent / "selected_case_manifest.csv",
        index=False,
    )

    device = torch.device(args.device)
    args.gpus = [0]

    print("\nExperiment 3: Spatial and regional failure localization")
    print("-" * 62)
    print(f"GPU:                  {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint:           {checkpoint_path}")
    print(f"Stages:               {int(args.iters) + 1}")
    print(f"Batch size:           {args.batch_size}")
    print(f"Boundary threshold:   {args.boundary_threshold}")
    print(f"Boundary radius:      {args.boundary_radius}")
    print(f"Selected cases:       {len(selected_keys)}")
    print(f"Output:               {output_path}\n")

    model = RAFT(args)
    load_ckpt(model, str(checkpoint_path))
    model = model.to(device)
    model.eval()

    started_at = datetime.now(timezone.utc)
    start_clock = time.perf_counter()

    rows = run_experiment(
        model,
        args,
        device=device,
        selected_keys=selected_keys,
        visualization_dir=visualization_dir,
    )

    write_csv(rows, output_path)

    elapsed_seconds = time.perf_counter() - start_clock
    finished_at = datetime.now(timezone.utc)

    metadata = {
        "experiment": "experiment3_spatial_failure_localization",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "sea_raft_commit": command_output(
            ["git", "-C", str(SEA_RAFT), "rev-parse", "HEAD"]
        ),
        "sea_raft_tracked_diff": command_output(
            ["git", "-C", str(SEA_RAFT), "diff", "--name-only"]
        ),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config_path": str(config_path),
        "boundary_definition": {
            "neighbor_flow_difference_threshold_pixels": float(
                args.boundary_threshold
            ),
            "dilation_radius_pixels": int(args.boundary_radius),
        },
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "limit": args.limit,
        "stage_count": int(args.iters) + 1,
        "region_names": sorted({str(row["region"]) for row in rows}),
        "row_count": len(rows),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
    }

    metadata_path = output_path.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nExperiment 3 extraction complete.")
    print(f"Rows written:     {len(rows)}")
    print(f"Metrics:          {output_path}")
    print(f"Metadata:         {metadata_path}")
    print(f"Visualizations:   {visualization_dir}")


if __name__ == "__main__":
    main()
