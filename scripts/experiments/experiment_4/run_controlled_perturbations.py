#!/usr/bin/env python3
"""
Lastly, experiment 4. Now we perform controlled appearance perturbations on MPI-Sintel Clean.

For what purpose?
-------
Apply controlled appearance interventions while preserving the original
ground-truth flow, then measure:

- change in direct endpoint error relative to unmodified Clean;
- change in high-error-pixel prevalence;
- change in SEA-RAFT's mol_heatmap reliability score;
- whether the regional failure pattern resembles the natural Clean-to-Final gap.

"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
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
from utils.utils import load_ckpt  # type: ignore  # noqa: E402


class CleanSintelDataset(Dataset):
    """Sintel Clean with stable scene/frame keys and occlusion masks."""

    def __init__(self) -> None:
        self.base = searaft_datasets.MpiSintel(
            split="training",
            dstype="clean",
            root=str(SINTEL_ROOT),
        )

        self.keys = [
            self._key_from_dataset(index)
            for index in range(len(self.base))
        ]

        # Use a stable scene/frame order rather than filesystem glob order.
        self.order = sorted(
            range(len(self.base)),
            key=lambda index: self.keys[index],
        )

    def _key_from_dataset(self, index: int) -> tuple[str, str, str]:
        scene = str(self.base.extra_info[index][0])
        source_path, target_path = self.base.image_list[index]
        return (
            scene,
            Path(source_path).name,
            Path(target_path).name,
        )

    def __len__(self) -> int:
        return len(self.order)

    def key_for_index(self, stable_index: int) -> tuple[str, str, str]:
        base_index = self.order[stable_index]
        return self.keys[base_index]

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
            raise FileNotFoundError(f"Missing Sintel occlusion mask: {path}")

        array = np.array(Image.open(path), copy=True)
        if array.ndim == 3:
            array = array[..., 0]

        return torch.from_numpy((array > 0).astype(np.uint8))

    def __getitem__(self, stable_index: int):
        base_index = self.order[stable_index]
        image1, image2, flow, valid = self.base.fetch(base_index)

        scene, source_frame, _ = self.keys[base_index]
        occlusion = self._load_occlusion_mask(scene, source_frame)

        return (
            stable_index,
            image1,
            image2,
            flow,
            valid,
            occlusion,
        )


def default_conditions() -> list[dict[str, Any]]:
    """Controlled interventions. Baseline must remain first."""

    conditions: list[dict[str, Any]] = [
        {
            "condition": "baseline",
            "family": "baseline",
            "strength": 0.0,
            "strength_label": "unmodified",
        }
    ]

    for sigma in (0.75, 1.5, 3.0):
        conditions.append(
            {
                "condition": f"gaussian_blur_sigma_{sigma:g}",
                "family": "gaussian_blur",
                "strength": float(sigma),
                "strength_label": f"sigma={sigma:g}",
            }
        )

    for factor in (0.75, 0.5, 0.25):
        conditions.append(
            {
                "condition": f"contrast_factor_{factor:g}",
                "family": "contrast",
                "strength": float(factor),
                "strength_label": f"factor={factor:g}",
            }
        )

    for standard_deviation in (5.0, 15.0, 30.0):
        conditions.append(
            {
                "condition": f"gaussian_noise_std_{standard_deviation:g}",
                "family": "gaussian_noise",
                "strength": float(standard_deviation),
                "strength_label": f"std={standard_deviation:g}",
            }
        )

    for ev in (-1.0, -0.5, 0.5, 1.0):
        label = str(ev).replace("-", "minus_").replace(".", "_")
        conditions.append(
            {
                "condition": f"temporal_exposure_ev_{label}",
                "family": "temporal_exposure",
                "strength": float(ev),
                "strength_label": f"EV={ev:+g}",
            }
        )

    for alpha in (0.1, 0.25, 0.5):
        conditions.append(
            {
                "condition": f"haze_alpha_{alpha:g}",
                "family": "haze",
                "strength": float(alpha),
                "strength_label": f"alpha={alpha:g}",
            }
        )

    return conditions


def stable_seed(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def gaussian_kernel(
    sigma: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    coordinates = torch.arange(
        -radius,
        radius + 1,
        device=device,
        dtype=dtype,
    )
    kernel_1d = torch.exp(
        -(coordinates ** 2) / (2.0 * float(sigma) ** 2)
    )
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d


def apply_gaussian_blur(
    image: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    kernel = gaussian_kernel(
        sigma,
        device=image.device,
        dtype=image.dtype,
    )
    radius = kernel.shape[-1] // 2
    channels = image.shape[1]

    weight = kernel.expand(channels, 1, -1, -1)
    padded = F.pad(
        image,
        (radius, radius, radius, radius),
        mode="reflect",
    )
    return F.conv2d(
        padded,
        weight,
        groups=channels,
    )


def deterministic_noise(
    image: torch.Tensor,
    *,
    standard_deviation: float,
    seeds: list[int],
) -> torch.Tensor:
    noise_parts: list[torch.Tensor] = []

    for sample_index, seed in enumerate(seeds):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))

        sample_noise = torch.randn(
            image[sample_index].shape,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        noise_parts.append(sample_noise)

    noise = torch.stack(noise_parts, dim=0).to(
        device=image.device,
        dtype=image.dtype,
    )

    return image + float(standard_deviation) * noise


def apply_condition(
    image1: torch.Tensor,
    image2: torch.Tensor,
    condition: dict[str, Any],
    *,
    keys: list[tuple[str, str, str]],
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    family = str(condition["family"])
    strength = float(condition["strength"])

    if family == "baseline":
        return image1, image2

    if family == "gaussian_blur":
        return (
            apply_gaussian_blur(image1, strength),
            apply_gaussian_blur(image2, strength),
        )

    if family == "contrast":
        center = 127.5
        return (
            (image1 - center) * strength + center,
            (image2 - center) * strength + center,
        )

    if family == "gaussian_noise":
        seeds1 = [
            stable_seed(seed, *key, condition["condition"], "frame1")
            for key in keys
        ]
        seeds2 = [
            stable_seed(seed, *key, condition["condition"], "frame2")
            for key in keys
        ]
        return (
            deterministic_noise(
                image1,
                standard_deviation=strength,
                seeds=seeds1,
            ),
            deterministic_noise(
                image2,
                standard_deviation=strength,
                seeds=seeds2,
            ),
        )

    if family == "temporal_exposure":
        gain = 2.0 ** strength
        return image1, image2 * gain

    if family == "haze":
        airlight = 255.0
        return (
            image1 * (1.0 - strength) + airlight * strength,
            image2 * (1.0 - strength) + airlight * strength,
        )

    raise ValueError(f"Unknown perturbation family: {family}")


def all_stage_outputs(
    model: torch.nn.Module,
    args: argparse.Namespace,
    image1: torch.Tensor,
    image2: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    scale_up = 2 ** int(args.scale)
    scale_down = 0.5 ** int(args.scale)

    image1 = image1.clamp(0.0, 255.0)
    image2 = image2.clamp(0.0, 255.0)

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
            f"Expected {expected_stages} stages, found "
            f"{len(flows)} flows and {len(infos)} info tensors."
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


def mol_heatmap_score(
    info: torch.Tensor,
    args: argparse.Namespace,
) -> torch.Tensor:
    raw_b = info[:, 2:4]
    log_b = torch.zeros_like(raw_b)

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

    weights = info[:, :2].softmax(dim=1)
    return (weights * log_b).sum(dim=1)


def ground_truth_motion_boundary(
    flow: torch.Tensor,
    *,
    threshold: float,
    dilation_radius: int,
) -> torch.Tensor:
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
        "visible_boundary": visible_mask & boundary_mask,
        "visible_non_boundary": visible_mask & non_boundary_mask,
    }


def masked_mean(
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


FIELDNAMES = [
    "dataset_index",
    "scene",
    "source_frame",
    "target_frame",
    "condition",
    "family",
    "strength",
    "strength_label",
    "stage",
    "stage_name",
    "region",
    "pixel_count",
    "epe_mean",
    "bad3_fraction",
    "mol_heatmap_mean",
]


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


@torch.inference_mode()
def run_experiment(
    model: torch.nn.Module,
    args: argparse.Namespace,
    *,
    device: torch.device,
    conditions: list[dict[str, Any]],
    output_path: Path,
) -> int:
    dataset = CleanSintelDataset()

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

    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row_count = 0

    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()

        progress = tqdm(
            loader,
            total=len(loader),
            desc="Experiment 5",
            unit="batch",
            dynamic_ncols=True,
        )

        for (
            indices,
            image1,
            image2,
            flow_gt,
            valid,
            occlusion,
        ) in progress:
            image1 = image1.to(device, non_blocking=True)
            image2 = image2.to(device, non_blocking=True)
            flow_gt = flow_gt.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            occlusion = occlusion.to(device, non_blocking=True)

            keys = [
                dataset.key_for_index(int(index_value))
                for index_value in indices.tolist()
            ]

            boundary = ground_truth_motion_boundary(
                flow_gt,
                threshold=float(args.boundary_threshold),
                dilation_radius=int(args.boundary_radius),
            )
            masks = region_masks(valid, occlusion, boundary)

            for condition_index, condition in enumerate(conditions):
                perturbed1, perturbed2 = apply_condition(
                    image1,
                    image2,
                    condition,
                    keys=keys,
                    seed=int(args.seed),
                )

                flows, infos = all_stage_outputs(
                    model,
                    args,
                    perturbed1,
                    perturbed2,
                )

                selected_stages = [0, int(args.iters)]

                for stage in selected_stages:
                    flow = flows[stage]
                    info = infos[stage]

                    epe = torch.linalg.vector_norm(
                        flow - flow_gt,
                        dim=1,
                    )
                    bad3 = (epe > 3.0).float()
                    uncertainty = mol_heatmap_score(info, args)

                    region_names = ["all_valid"]

                    if stage == int(args.iters):
                        region_names.extend(
                            [
                                "occluded",
                                "visible",
                                "motion_boundary",
                                "non_boundary",
                                "visible_boundary",
                                "visible_non_boundary",
                            ]
                        )

                    for region_name in region_names:
                        mask = masks[region_name]

                        counts, epe_means = masked_mean(epe, mask)
                        _, bad3_means = masked_mean(bad3, mask)
                        _, uncertainty_means = masked_mean(uncertainty, mask)

                        for batch_position, dataset_index_value in enumerate(
                            indices.tolist()
                        ):
                            dataset_index = int(dataset_index_value)
                            scene, source_frame, target_frame = keys[batch_position]

                            writer.writerow(
                                {
                                    "dataset_index": dataset_index,
                                    "scene": scene,
                                    "source_frame": source_frame,
                                    "target_frame": target_frame,
                                    "condition": condition["condition"],
                                    "family": condition["family"],
                                    "strength": condition["strength"],
                                    "strength_label": condition["strength_label"],
                                    "stage": stage,
                                    "stage_name": (
                                        "initial"
                                        if stage == 0
                                        else f"refinement_{stage}"
                                    ),
                                    "region": region_name,
                                    "pixel_count": counts[batch_position],
                                    "epe_mean": epe_means[batch_position],
                                    "bad3_fraction": bad3_means[batch_position],
                                    "mol_heatmap_mean": uncertainty_means[
                                        batch_position
                                    ],
                                }
                            )
                            row_count += 1

                progress.set_postfix(
                    condition=f"{condition_index + 1}/{len(conditions)}"
                )

            file.flush()

    temporary.replace(output_path)
    return row_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 5 controlled Sintel Clean perturbations."
    )
    parser.add_argument("--cfg", required=True, type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=515)
    parser.add_argument("--boundary-threshold", type=float, default=1.0)
    parser.add_argument("--boundary-radius", type=int, default=2)
    parser.add_argument(
        "--families",
        nargs="+",
        choices=(
            "gaussian_blur",
            "contrast",
            "gaussian_noise",
            "temporal_exposure",
            "haze",
        ),
        default=None,
        help="Optional subset of perturbation families. Baseline is always included.",
    )
    parser.add_argument(
        "--max-conditions",
        type=int,
        default=None,
        help="Optional limit including baseline, useful for smoke tests.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(
            PROJECT
            / "results"
            / "experiment5"
            / "perturbation_metrics.csv"
        ),
    )
    args = parse_args(parser)

    output_path = Path(args.output).expanduser().resolve()
    checkpoint_path = Path(args.model).expanduser().resolve()
    config_path = Path(args.cfg).expanduser().resolve()

    conditions = default_conditions()

    if args.families:
        allowed = set(args.families)
        conditions = [
            condition
            for condition in conditions
            if condition["family"] == "baseline"
            or condition["family"] in allowed
        ]

    if args.max_conditions is not None:
        conditions = conditions[: int(args.max_conditions)]

    if not conditions or conditions[0]["family"] != "baseline":
        raise RuntimeError("Baseline condition must be included first.")

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a CUDA/HIP GPU.")

    device = torch.device(args.device)
    args.gpus = [0]

    print("\nExperiment 5: Controlled appearance perturbations")
    print("-" * 58)
    print(f"GPU:                  {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint:           {checkpoint_path}")
    print(f"Pairs:                {'limited' if args.limit else 'all 1041'}")
    print(f"Batch size:           {args.batch_size}")
    print(f"Conditions:           {len(conditions)}")
    print(f"Boundary threshold:   {args.boundary_threshold}")
    print(f"Boundary radius:      {args.boundary_radius}")
    print(f"Output:               {output_path}")
    print("\nConditions:")
    for condition in conditions:
        print(
            f"  - {condition['condition']} "
            f"({condition['strength_label']})"
        )
    print()

    model = RAFT(args)
    load_ckpt(model, str(checkpoint_path))
    model = model.to(device)
    model.eval()

    started_at = datetime.now(timezone.utc)
    start_clock = time.perf_counter()

    row_count = run_experiment(
        model,
        args,
        device=device,
        conditions=conditions,
        output_path=output_path,
    )

    elapsed_seconds = time.perf_counter() - start_clock
    finished_at = datetime.now(timezone.utc)

    metadata = {
        "experiment": "experiment5_controlled_perturbations",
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
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "limit": args.limit,
        "seed": int(args.seed),
        "conditions": conditions,
        "boundary_definition": {
            "neighbor_flow_difference_threshold_pixels": float(
                args.boundary_threshold
            ),
            "dilation_radius_pixels": int(args.boundary_radius),
        },
        "recorded_stages": [0, int(args.iters)],
        "final_stage_regions": [
            "all_valid",
            "occluded",
            "visible",
            "motion_boundary",
            "non_boundary",
            "visible_boundary",
            "visible_non_boundary",
        ],
        "row_count": row_count,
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

    print("\nExperiment 5 extraction complete.")
    print(f"Rows written: {row_count}")
    print(f"Metrics:      {output_path}")
    print(f"Metadata:     {metadata_path}")


if __name__ == "__main__":
    main()
