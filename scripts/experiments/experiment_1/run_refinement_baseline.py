
#!/usr/bin/env python3
"""
Code for experiment 1: SEA-RAFT refinement baseline.

Runs the released SEA-RAFT checkpoint on MPI-Sintel Clean and Final and
records compact per-image metrics for:

    stage 0: directly regressed initial flow
    stages 1..N: iterative refinements

We make sure ensure that the original code of SEA-RAFT is not touched. This script does not modify the upstream SEA-RAFT repository. It imports the
upstream model and uses the project's runtime .flo compatibility patch. (The original SEA-RAFT code is not included in this repo)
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

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "src" / "SEA-RAFT").is_dir():
            return candidate
    raise RuntimeError(
        "Could not locate the project root. Expected src/SEA-RAFT above this script."
    )


PROJECT = find_project_root()
SEA_RAFT = PROJECT / "src" / "SEA-RAFT"
SEA_RAFT_CORE = SEA_RAFT / "core"
SINTEL_ROOT = SEA_RAFT / "datasets" / "Sintel"

# Make the unmodified upstream implementation importable.
sys.path.insert(0, str(SEA_RAFT))
sys.path.insert(0, str(SEA_RAFT_CORE))
os.chdir(SEA_RAFT)


def apply_project_compatibility_patch() -> None:
    """Load and apply the existing runtime .flo compatibility patch."""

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

# These imports deliberately occur after applying the compatibility patch.
import datasets as searaft_datasets  # type: ignore  # noqa: E402
from config.parser import parse_args  # type: ignore  # noqa: E402
from raft import RAFT  # type: ignore  # noqa: E402
from utils.utils import load_ckpt  # type: ignore  # noqa: E402


class IndexedSintel(Dataset):
    """
    Return the upstream Sintel sample together with its original dataset index.

    Calling fetch() directly is intentional: it exposes real file-loading errors
    instead of using the upstream __getitem__ retry loop.
    """

    def __init__(self, rendering: str) -> None:
        self.base = searaft_datasets.MpiSintel(
            split="training",
            dstype=rendering,
            root=str(SINTEL_ROOT),
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image1, image2, flow, valid = self.base.fetch(index)
        return index, image1, image2, flow, valid


def uncertainty_log_scale(info: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    """
    Reproduce the uncertainty heatmap score from SEA-RAFT custom.py.

    Returns one scalar per pixel. Larger values indicate a broader predicted
    Laplace scale under the authors' visualization formula. This is an
    uncertainty score, not a calibrated probability of error.
    """

    if info.ndim != 4 or info.shape[1] < 4:
        raise ValueError(f"Expected info with shape [B, >=4, H, W], got {info.shape}")

    raw_b = info[:, 2:4]
    log_b = torch.zeros_like(raw_b)
    weight = info[:, 0:2].softmax(dim=1)

    log_b[:, 0] = torch.clamp(
        raw_b[:, 0],
        min=0.0,
        max=float(args.var_max),
    )
    log_b[:, 1] = torch.clamp(
        raw_b[:, 1],
        min=float(args.var_min),
        max=0.0,
    )

    return (log_b * weight).sum(dim=1)


def all_stage_predictions(
    model: torch.nn.Module,
    args: argparse.Namespace,
    image1: torch.Tensor,
    image2: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    Run SEA-RAFT and return every flow/info stage at the original resolution.

    This follows the same scale/downscale convention used by upstream
    evaluate.py, but retains all stages instead of only the final one.
    """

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
    infos = list(output["info"])

    expected_stages = int(args.iters) + 1
    if len(flows) != expected_stages or len(infos) != expected_stages:
        raise RuntimeError(
            f"Expected {expected_stages} stages, got "
            f"{len(flows)} flow and {len(infos)} info tensors."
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
        infos = [
            F.interpolate(
                info,
                scale_factor=scale_down,
                mode="area",
            )
            for info in infos
        ]

    return flows, infos


def tensor_batch_values(tensor: torch.Tensor) -> list[float]:
    return [float(value) for value in tensor.detach().cpu().tolist()]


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
    "rendering",
    "dataset_index",
    "scene",
    "source_frame",
    "target_frame",
    "stage",
    "stage_name",
    "height",
    "width",
    "valid_fraction",
    "gt_flow_magnitude_mean",
    "pred_flow_magnitude_mean",
    "epe_mean",
    "bad1_fraction",
    "bad3_fraction",
    "bad5_fraction",
    "uncertainty_log_scale_mean",
    "uncertainty_log_scale_std",
]


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")

    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(output_path)


@torch.inference_mode()
def evaluate_rendering(
    model: torch.nn.Module,
    args: argparse.Namespace,
    rendering: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    indexed_dataset = IndexedSintel(rendering)
    base_dataset = indexed_dataset.base

    if args.limit is not None:
        count = min(int(args.limit), len(indexed_dataset))
        loader_dataset: Dataset = Subset(indexed_dataset, range(count))
    else:
        loader_dataset = indexed_dataset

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
        desc=f"Experiment 1 - {rendering}",
        unit="batch",
        dynamic_ncols=True,
    )

    for indices, image1, image2, flow_gt, valid in progress:
        image1 = image1.to(device, non_blocking=True)
        image2 = image2.to(device, non_blocking=True)
        flow_gt = flow_gt.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        flows, infos = all_stage_predictions(
            model=model,
            args=args,
            image1=image1,
            image2=image2,
        )

        gt_magnitude = torch.linalg.vector_norm(flow_gt, dim=1)
        gt_magnitude_mean = gt_magnitude.mean(dim=(1, 2))
        valid_fraction = valid.float().mean(dim=(1, 2))

        for stage, (pred_flow, info) in enumerate(zip(flows, infos)):
            epe_map = torch.linalg.vector_norm(pred_flow - flow_gt, dim=1)
            pred_magnitude = torch.linalg.vector_norm(pred_flow, dim=1)
            uncertainty = uncertainty_log_scale(info, args)

            epe_mean = epe_map.mean(dim=(1, 2))
            bad1 = (epe_map > 1.0).float().mean(dim=(1, 2))
            bad3 = (epe_map > 3.0).float().mean(dim=(1, 2))
            bad5 = (epe_map > 5.0).float().mean(dim=(1, 2))
            pred_magnitude_mean = pred_magnitude.mean(dim=(1, 2))
            uncertainty_mean = uncertainty.mean(dim=(1, 2))
            uncertainty_std = uncertainty.std(dim=(1, 2), unbiased=False)

            batch_metrics = {
                "valid_fraction": tensor_batch_values(valid_fraction),
                "gt_flow_magnitude_mean": tensor_batch_values(gt_magnitude_mean),
                "pred_flow_magnitude_mean": tensor_batch_values(pred_magnitude_mean),
                "epe_mean": tensor_batch_values(epe_mean),
                "bad1_fraction": tensor_batch_values(bad1),
                "bad3_fraction": tensor_batch_values(bad3),
                "bad5_fraction": tensor_batch_values(bad5),
                "uncertainty_log_scale_mean": tensor_batch_values(uncertainty_mean),
                "uncertainty_log_scale_std": tensor_batch_values(uncertainty_std),
            }

            for batch_position, dataset_index_value in enumerate(indices.tolist()):
                dataset_index = int(dataset_index_value)
                scene, frame_index = base_dataset.extra_info[dataset_index]
                source_path, target_path = base_dataset.image_list[dataset_index]

                rows.append(
                    {
                        "rendering": rendering,
                        "dataset_index": dataset_index,
                        "scene": str(scene),
                        "source_frame": Path(source_path).name,
                        "target_frame": Path(target_path).name,
                        "stage": stage,
                        "stage_name": (
                            "initial"
                            if stage == 0
                            else f"refinement_{stage}"
                        ),
                        "height": int(flow_gt.shape[-2]),
                        "width": int(flow_gt.shape[-1]),
                        **{
                            key: values[batch_position]
                            for key, values in batch_metrics.items()
                        },
                    }
                )

        final_stage = int(args.iters)
        final_rows = [
            row
            for row in rows
            if int(row["stage"]) == final_stage
        ]
        if final_rows:
            running_final_epe = float(
                np.mean([float(row["epe_mean"]) for row in final_rows])
            )
            progress.set_postfix(final_EPE=f"{running_final_epe:.4f}")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Record per-image SEA-RAFT refinement and uncertainty metrics "
            "on MPI-Sintel Clean and Final."
        )
    )
    parser.add_argument("--cfg", required=True, type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument(
        "--renderings",
        nargs="+",
        choices=("clean", "final"),
        default=("clean", "final"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of image pairs per rendering for a smoke test.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT / "results" / "experiment1" / "refinement_metrics.csv"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")

    args = parse_args(parser)

    output_path = Path(args.output).expanduser().resolve()
    checkpoint_path = Path(args.model).expanduser().resolve()
    config_path = Path(args.cfg).expanduser().resolve()
    device = torch.device(args.device)

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a CUDA/HIP GPU.")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    if not SINTEL_ROOT.is_dir():
        raise FileNotFoundError(f"Sintel root not found: {SINTEL_ROOT}")

    print("\nExperiment 1: SEA-RAFT refinement baseline")
    print("-" * 52)
    print(f"Project:     {PROJECT}")
    print(f"SEA-RAFT:    {SEA_RAFT}")
    print(f"Checkpoint:  {checkpoint_path}")
    print(f"Config:      {config_path}")
    print(f"GPU:         {torch.cuda.get_device_name(0)}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"HIP:         {torch.version.hip}")
    print(f"Iterations:  {args.iters}")
    print(f"Stages:      {int(args.iters) + 1}")
    print(f"Batch size:  {args.batch_size}")
    print(f"Workers:     {args.num_workers}")
    print(f"Limit:       {args.limit}")
    print(f"Output:      {output_path}\n")

    args.gpus = [0]

    model = RAFT(args)
    load_ckpt(model, str(checkpoint_path))
    model = model.to(device)
    model.eval()

    started_at = datetime.now(timezone.utc)
    start_clock = time.perf_counter()

    all_rows: list[dict[str, Any]] = []

    for rendering in args.renderings:
        rendering_rows = evaluate_rendering(
            model=model,
            args=args,
            rendering=rendering,
            device=device,
        )
        all_rows.extend(rendering_rows)

        # Preserve completed work after each rendering.
        write_csv(all_rows, output_path)

        final_stage_rows = [
            row
            for row in rendering_rows
            if int(row["stage"]) == int(args.iters)
        ]
        final_epe = float(
            np.mean([float(row["epe_mean"]) for row in final_stage_rows])
        )
        print(f"{rendering} final-stage mean EPE: {final_epe:.6f}")

    elapsed_seconds = time.perf_counter() - start_clock
    finished_at = datetime.now(timezone.utc)

    write_csv(all_rows, output_path)

    metadata = {
        "experiment": "experiment1_refinement_baseline",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "project_root": str(PROJECT),
        "sea_raft_commit": command_output(
            ["git", "-C", str(SEA_RAFT), "rev-parse", "HEAD"]
        ),
        "sea_raft_tracked_diff": command_output(
            ["git", "-C", str(SEA_RAFT), "diff", "--name-only"]
        ),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config_path": str(config_path),
        "renderings": list(args.renderings),
        "limit_per_rendering": args.limit,
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "iterations": int(args.iters),
        "stage_count": int(args.iters) + 1,
        "uncertainty_definition": (
            "SEA-RAFT custom.py heatmap score: mixture-weighted clamped log scale"
        ),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
        "row_count": len(all_rows),
    }

    metadata_path = output_path.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nExperiment 1 extraction complete.")
    print(f"Rows written: {len(all_rows)}")
    print(f"Metrics:      {output_path}")
    print(f"Metadata:     {metadata_path}")


if __name__ == "__main__":
    main()
