#!/usr/bin/env python3
"""
This is experiment 3. Here we perform SEA-RAFT uncertainty reliability and direct-error detection.

This script evaluates whether SEA-RAFT's probabilistic outputs identify directly
measured optical-flow errors. The primary target is ground-truth endpoint error,
not the model's uncertainty itself.

For every Sintel sequence, rendering, prediction stage, and selected region, the
script evaluates several candidate ranking scores:

Model-derived scores:
--------------------a
- mol_heatmap:
    - The authors' custom.py uncertainty visualization score:
      mixture-weighted clamped log scale.
- expected_scale:
    - Mixture-weighted Laplace scale in linear space.
- mixture_entropy:
    - Entropy of the two mixture weights.

Simple baselines:
----------------
- flow_magnitude:
    - Magnitude of the predicted flow.
- refinement_delta:
    - Magnitude of the change from the previous stage (stages 1-4 only).

Direct targets and proper score:
-------------------------------
- Continuous per-pixel endpoint error (EPE).
- Binary high-error target: EPE > --error-threshold (default: 3 pixels).
- Exact Mixture-of-Laplace negative log-likelihood using the model output and
  ground-truth flow.

The script pools a deterministic pixel sample within each Sintel sequence to
compute ranking metrics while computing exact full-region means for EPE, bad3,
uncertainty scores, and NLL. This keeps storage compact and uses the Sintel
sequence as the statistical unit.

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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr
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
            raise RuntimeError(
                "Clean and Final do not contain identical frame-pair keys."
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
        result: dict[tuple[str, str, str], int] = {}

        for index in range(len(dataset)):
            key = self._key_from_dataset(dataset, index)
            if key in result:
                raise RuntimeError(f"Duplicate Sintel frame-pair key: {key}")
            result[key] = index

        return result

    def __len__(self) -> int:
        return len(self.pairs)

    def key_for_index(self, index: int) -> tuple[str, str, str]:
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
            raise FileNotFoundError(f"Missing Sintel occlusion mask: {path}")

        array = np.array(Image.open(path), copy=True)
        if array.ndim == 3:
            array = array[..., 0]

        return torch.from_numpy((array > 0).astype(np.uint8))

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
            raise RuntimeError(f"Flow-shape mismatch for pair {key}")

        scene, source_frame, _ = key
        occlusion = self._load_occlusion_mask(scene, source_frame)

        valid = torch.minimum(clean_valid, final_valid)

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


def all_stage_outputs(
    model: torch.nn.Module,
    args: argparse.Namespace,
    image1: torch.Tensor,
    image2: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return every flow and probabilistic-info stage at input resolution."""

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


def probabilistic_maps(
    info: torch.Tensor,
    flow_prediction: torch.Tensor,
    flow_ground_truth: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    """
    Derive model scores and the exact Mixture-of-Laplace NLL.

    The mol_heatmap score exactly follows official custom.py:
        sum_k softmax(logit)_k * clamped_log_scale_k

    expected_scale is the same mixture in linear scale.
    mixture_entropy measures ambiguity in the two mixture weights.

    mol_nll_sum_xy follows the loss formula in core/raft.py and sums the two
    axis-wise NLL terms into one per-pixel proper score.
    """

    if info.ndim != 4 or info.shape[1] < 4:
        raise ValueError(f"Expected info [B,>=4,H,W], got {tuple(info.shape)}")

    logits = info[:, :2]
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

    weights = logits.softmax(dim=1)
    mol_heatmap = (weights * log_b).sum(dim=1)
    expected_scale = (weights * torch.exp(log_b)).sum(dim=1)

    mixture_entropy = -(
        weights * torch.log(weights.clamp_min(1e-12))
    ).sum(dim=1)

    absolute_error = (
        flow_ground_truth - flow_prediction
    ).abs().unsqueeze(2)

    term2 = absolute_error * torch.exp(-log_b).unsqueeze(1)
    term1 = logits - math.log(2.0) - log_b

    axis_nll = (
        torch.logsumexp(logits, dim=1, keepdim=True)
        - torch.logsumexp(
            term1.unsqueeze(1) - term2,
            dim=2,
        )
    )

    mol_nll_sum_xy = axis_nll.sum(dim=1)

    return {
        "mol_heatmap": mol_heatmap,
        "expected_scale": expected_scale,
        "mixture_entropy": mixture_entropy,
        "mol_nll_sum_xy": mol_nll_sum_xy,
    }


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
        "occluded_boundary": occluded_mask & boundary_mask,
        "occluded_non_boundary": occluded_mask & non_boundary_mask,
    }


def stable_seed(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def sample_flat_indices(
    mask: torch.Tensor,
    *,
    maximum: int,
    seed: int,
) -> torch.Tensor:
    valid_indices = torch.nonzero(
        mask.reshape(-1),
        as_tuple=False,
    ).squeeze(1)

    count = int(valid_indices.numel())

    if count <= maximum:
        return valid_indices

    rng = np.random.default_rng(seed)
    chosen_positions = rng.choice(
        count,
        size=int(maximum),
        replace=False,
    )
    chosen_positions.sort()

    positions = torch.from_numpy(chosen_positions).to(
        device=valid_indices.device,
        dtype=torch.long,
    )
    return valid_indices[positions]


def safe_spearman(score: np.ndarray, epe: np.ndarray) -> float:
    if score.size < 2:
        return float("nan")

    if np.allclose(score, score[0]) or np.allclose(epe, epe[0]):
        return float("nan")

    return float(spearmanr(score, epe).statistic)


def ranking_metrics(
    score: np.ndarray,
    epe: np.ndarray,
    *,
    error_threshold: float,
) -> dict[str, float | int]:
    finite = np.isfinite(score) & np.isfinite(epe)
    score = score[finite]
    epe = epe[finite]

    count = int(score.size)

    if count == 0:
        return {
            "sample_count": 0,
            "positive_fraction": float("nan"),
            "score_mean": float("nan"),
            "epe_mean_sample": float("nan"),
            "auroc": float("nan"),
            "auprc": float("nan"),
            "spearman": float("nan"),
            "aurc": float("nan"),
            "risk_at_50_coverage": float("nan"),
        }

    target = epe > float(error_threshold)
    positive_fraction = float(target.mean())

    if np.unique(target).size == 2:
        auroc = float(roc_auc_score(target, score))
        auprc = float(average_precision_score(target, score))
    else:
        auroc = float("nan")
        auprc = float("nan")

    order = np.argsort(score, kind="stable")
    ordered_epe = epe[order]
    cumulative_risk = (
        np.cumsum(ordered_epe)
        / np.arange(1, count + 1)
    )
    coverage = np.arange(1, count + 1) / count

    aurc = float(
        np.trapezoid(
            np.concatenate(([cumulative_risk[0]], cumulative_risk)),
            np.concatenate(([0.0], coverage)),
        )
    )

    index_50 = max(0, int(np.ceil(0.5 * count)) - 1)

    return {
        "sample_count": count,
        "positive_fraction": positive_fraction,
        "score_mean": float(score.mean()),
        "epe_mean_sample": float(epe.mean()),
        "auroc": auroc,
        "auprc": auprc,
        "spearman": safe_spearman(score, epe),
        "aurc": aurc,
        "risk_at_50_coverage": float(cumulative_risk[index_50]),
    }


def risk_coverage_rows(
    score: np.ndarray,
    epe: np.ndarray,
    *,
    coverages: np.ndarray,
) -> list[dict[str, float]]:
    finite = np.isfinite(score) & np.isfinite(epe)
    score = score[finite]
    epe = epe[finite]

    if score.size == 0:
        return []

    order = np.argsort(score, kind="stable")
    ordered_epe = epe[order]
    cumulative_risk = (
        np.cumsum(ordered_epe)
        / np.arange(1, ordered_epe.size + 1)
    )

    rows: list[dict[str, float]] = []

    for coverage in coverages:
        index = max(
            0,
            min(
                ordered_epe.size - 1,
                int(np.ceil(float(coverage) * ordered_epe.size)) - 1,
            ),
        )
        rows.append(
            {
                "coverage": float(coverage),
                "risk_mean_epe": float(cumulative_risk[index]),
            }
        )

    return rows


def decile_rows(
    score: np.ndarray,
    epe: np.ndarray,
    *,
    error_threshold: float,
) -> list[dict[str, float | int]]:
    finite = np.isfinite(score) & np.isfinite(epe)
    score = score[finite]
    epe = epe[finite]

    if score.size < 10:
        return []

    order = np.argsort(score, kind="stable")
    bins = np.array_split(order, 10)

    rows: list[dict[str, float | int]] = []

    for decile_index, indices in enumerate(bins, start=1):
        if indices.size == 0:
            continue

        rows.append(
            {
                "decile": decile_index,
                "sample_count": int(indices.size),
                "score_mean": float(score[indices].mean()),
                "epe_mean": float(epe[indices].mean()),
                "bad_fraction": float(
                    (epe[indices] > float(error_threshold)).mean()
                ),
            }
        )

    return rows


class SceneBuffer:
    """Accumulate sampled pixels and exact sums for one Sintel sequence."""

    def __init__(
        self,
        *,
        scene: str,
        error_threshold: float,
        coverage_grid: np.ndarray,
    ) -> None:
        self.scene = scene
        self.error_threshold = float(error_threshold)
        self.coverage_grid = coverage_grid

        self.entries: dict[
            tuple[str, int, str, str],
            dict[str, Any],
        ] = {}

    def add(
        self,
        *,
        rendering: str,
        stage: int,
        stage_name: str,
        region: str,
        mask: torch.Tensor,
        epe: torch.Tensor,
        nll: torch.Tensor,
        scores: dict[str, torch.Tensor],
        sample_indices: torch.Tensor,
    ) -> None:
        key = (rendering, int(stage), stage_name, region)

        entry = self.entries.setdefault(
            key,
            {
                "pixel_count": 0,
                "epe_sum": 0.0,
                "bad_sum": 0.0,
                "nll_sum": 0.0,
                "score_sums": defaultdict(float),
                "sample_epe": [],
                "sample_scores": defaultdict(list),
            },
        )

        count = int(mask.sum().item())
        if count == 0:
            return

        masked_epe = epe[mask]
        masked_nll = nll[mask]

        entry["pixel_count"] += count
        entry["epe_sum"] += float(masked_epe.sum().item())
        entry["bad_sum"] += float(
            (masked_epe > self.error_threshold).sum().item()
        )
        entry["nll_sum"] += float(masked_nll.sum().item())

        for score_name, score_map in scores.items():
            entry["score_sums"][score_name] += float(
                score_map[mask].sum().item()
            )

        if sample_indices.numel() == 0:
            return

        sample_epe = (
            epe.reshape(-1)[sample_indices]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        entry["sample_epe"].append(sample_epe)

        for score_name, score_map in scores.items():
            sample_score = (
                score_map.reshape(-1)[sample_indices]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )
            entry["sample_scores"][score_name].append(sample_score)

    def flush(
        self,
    ) -> tuple[
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        exact_rows: list[dict[str, Any]] = []
        score_rows: list[dict[str, Any]] = []
        decile_output: list[dict[str, Any]] = []
        risk_output: list[dict[str, Any]] = []

        for (
            rendering,
            stage,
            stage_name,
            region,
        ), entry in sorted(self.entries.items()):
            count = int(entry["pixel_count"])

            if count == 0:
                continue

            exact_rows.append(
                {
                    "scene": self.scene,
                    "rendering": rendering,
                    "stage": stage,
                    "stage_name": stage_name,
                    "region": region,
                    "pixel_count": count,
                    "epe_mean_exact": entry["epe_sum"] / count,
                    "bad_fraction_exact": entry["bad_sum"] / count,
                    "mol_nll_mean_exact": entry["nll_sum"] / count,
                    "mol_heatmap_mean_exact": (
                        entry["score_sums"].get("mol_heatmap", float("nan"))
                        / count
                    ),
                    "expected_scale_mean_exact": (
                        entry["score_sums"].get("expected_scale", float("nan"))
                        / count
                    ),
                    "mixture_entropy_mean_exact": (
                        entry["score_sums"].get("mixture_entropy", float("nan"))
                        / count
                    ),
                }
            )

            if not entry["sample_epe"]:
                continue

            sampled_epe = np.concatenate(entry["sample_epe"])

            for score_name, score_parts in entry["sample_scores"].items():
                sampled_score = np.concatenate(score_parts)
                metrics = ranking_metrics(
                    sampled_score,
                    sampled_epe,
                    error_threshold=self.error_threshold,
                )

                score_rows.append(
                    {
                        "scene": self.scene,
                        "rendering": rendering,
                        "stage": stage,
                        "stage_name": stage_name,
                        "region": region,
                        "score_name": score_name,
                        **metrics,
                    }
                )

                for point in risk_coverage_rows(
                    sampled_score,
                    sampled_epe,
                    coverages=self.coverage_grid,
                ):
                    risk_output.append(
                        {
                            "scene": self.scene,
                            "rendering": rendering,
                            "stage": stage,
                            "stage_name": stage_name,
                            "region": region,
                            "score_name": score_name,
                            **point,
                        }
                    )

                if score_name == "mol_heatmap":
                    for row in decile_rows(
                        sampled_score,
                        sampled_epe,
                        error_threshold=self.error_threshold,
                    ):
                        decile_output.append(
                            {
                                "scene": self.scene,
                                "rendering": rendering,
                                "stage": stage,
                                "stage_name": stage_name,
                                "region": region,
                                "score_name": score_name,
                                **row,
                            }
                        )

        return exact_rows, score_rows, decile_output, risk_output


def write_rows(
    rows: list[dict[str, Any]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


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
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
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

    coverage_grid = np.linspace(0.05, 1.0, 20)

    exact_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    decile_rows_all: list[dict[str, Any]] = []
    risk_rows_all: list[dict[str, Any]] = []

    current_scene: str | None = None
    buffer: SceneBuffer | None = None

    progress = tqdm(
        loader,
        total=len(loader),
        desc="Experiment 4",
        unit="batch",
        dynamic_ncols=True,
    )

    def flush_current() -> None:
        nonlocal buffer
        if buffer is None:
            return

        exact, scores, deciles, risks = buffer.flush()
        exact_rows.extend(exact)
        score_rows.extend(scores)
        decile_rows_all.extend(deciles)
        risk_rows_all.extend(risks)
        buffer = None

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

        clean_flows, clean_infos = all_stage_outputs(
            model,
            args,
            clean_image1,
            clean_image2,
        )
        final_flows, final_infos = all_stage_outputs(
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

        rendering_outputs = {
            "clean": (clean_flows, clean_infos),
            "final": (final_flows, final_infos),
        }

        for batch_position, dataset_index_value in enumerate(indices.tolist()):
            dataset_index = int(dataset_index_value)
            scene, source_frame, _ = dataset.key_for_index(dataset_index)

            if current_scene is None:
                current_scene = scene
                buffer = SceneBuffer(
                    scene=scene,
                    error_threshold=float(args.error_threshold),
                    coverage_grid=coverage_grid,
                )
            elif scene != current_scene:
                flush_current()
                current_scene = scene
                buffer = SceneBuffer(
                    scene=scene,
                    error_threshold=float(args.error_threshold),
                    coverage_grid=coverage_grid,
                )

            assert buffer is not None

            sample_flow_gt = flow_gt[batch_position : batch_position + 1]

            for rendering, (flows, infos) in rendering_outputs.items():
                previous_flow: torch.Tensor | None = None

                for stage, (flow_batch, info_batch) in enumerate(
                    zip(flows, infos)
                ):
                    flow = flow_batch[batch_position : batch_position + 1]
                    info = info_batch[batch_position : batch_position + 1]

                    epe = torch.linalg.vector_norm(
                        flow - sample_flow_gt,
                        dim=1,
                    )

                    probabilistic = probabilistic_maps(
                        info,
                        flow,
                        sample_flow_gt,
                        args,
                    )

                    scores = {
                        "mol_heatmap": probabilistic["mol_heatmap"],
                        "expected_scale": probabilistic["expected_scale"],
                        "mixture_entropy": probabilistic["mixture_entropy"],
                        "flow_magnitude": torch.linalg.vector_norm(
                            flow,
                            dim=1,
                        ),
                    }

                    if previous_flow is not None:
                        scores["refinement_delta"] = (
                            torch.linalg.vector_norm(
                                flow - previous_flow,
                                dim=1,
                            )
                        )

                    stage_name = (
                        "initial"
                        if stage == 0
                        else f"refinement_{stage}"
                    )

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
                                "occluded_boundary",
                                "occluded_non_boundary",
                            ]
                        )

                    for region_name in region_names:
                        sample_mask = masks[region_name][
                            batch_position : batch_position + 1
                        ]

                        indices_flat = sample_flat_indices(
                            sample_mask[0],
                            maximum=int(args.pixels_per_region),
                            seed=stable_seed(
                                args.seed,
                                scene,
                                source_frame,
                                rendering,
                                stage,
                                region_name,
                            ),
                        )

                        buffer.add(
                            rendering=rendering,
                            stage=stage,
                            stage_name=stage_name,
                            region=region_name,
                            mask=sample_mask[0],
                            epe=epe[0],
                            nll=probabilistic["mol_nll_sum_xy"][0],
                            scores={
                                name: value[0]
                                for name, value in scores.items()
                            },
                            sample_indices=indices_flat,
                        )

                    previous_flow = flow

        progress.set_postfix(scene=current_scene)

    flush_current()

    return (
        exact_rows,
        score_rows,
        decile_rows_all,
        risk_rows_all,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 4 uncertainty reliability and error detection."
    )
    parser.add_argument("--cfg", required=True, type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=515)
    parser.add_argument("--pixels-per-region", type=int, default=2048)
    parser.add_argument("--error-threshold", type=float, default=3.0)
    parser.add_argument("--boundary-threshold", type=float, default=1.0)
    parser.add_argument("--boundary-radius", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT / "results" / "experiment4"),
    )
    args = parse_args(parser)

    output_dir = Path(args.output_dir).expanduser().resolve()
    checkpoint_path = Path(args.model).expanduser().resolve()
    config_path = Path(args.cfg).expanduser().resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a CUDA/HIP GPU.")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device(args.device)
    args.gpus = [0]

    print("\nExperiment 4: Uncertainty reliability and error detection")
    print("-" * 64)
    print(f"GPU:                  {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint:           {checkpoint_path}")
    print(f"Stages:               {int(args.iters) + 1}")
    print(f"Batch size:           {args.batch_size}")
    print(f"Pixels/region/image:  {args.pixels_per_region}")
    print(f"High-error threshold: {args.error_threshold} pixels")
    print(f"Boundary threshold:   {args.boundary_threshold}")
    print(f"Boundary radius:      {args.boundary_radius}")
    print(f"Limit:                {args.limit}")
    print(f"Output:               {output_dir}\n")

    model = RAFT(args)
    load_ckpt(model, str(checkpoint_path))
    model = model.to(device)
    model.eval()

    started_at = datetime.now(timezone.utc)
    start_clock = time.perf_counter()

    exact_rows, score_rows, decile_rows_all, risk_rows_all = run_experiment(
        model,
        args,
        device=device,
    )

    exact_path = output_dir / "sequence_exact_metrics.csv"
    score_path = output_dir / "sequence_score_metrics.csv"
    decile_path = output_dir / "sequence_decile_metrics.csv"
    risk_path = output_dir / "sequence_risk_coverage.csv"

    write_rows(exact_rows, exact_path)
    write_rows(score_rows, score_path)
    write_rows(decile_rows_all, decile_path)
    write_rows(risk_rows_all, risk_path)

    elapsed_seconds = time.perf_counter() - start_clock
    finished_at = datetime.now(timezone.utc)

    metadata = {
        "experiment": "experiment4_uncertainty_reliability",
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
        "pixels_per_region_per_image": int(args.pixels_per_region),
        "error_threshold_pixels": float(args.error_threshold),
        "boundary_definition": {
            "neighbor_flow_difference_threshold_pixels": float(
                args.boundary_threshold
            ),
            "dilation_radius_pixels": int(args.boundary_radius),
        },
        "model_scores": [
            "mol_heatmap",
            "expected_scale",
            "mixture_entropy",
        ],
        "baselines": [
            "flow_magnitude",
            "refinement_delta",
        ],
        "proper_score": "mol_nll_sum_xy",
        "exact_row_count": len(exact_rows),
        "score_row_count": len(score_rows),
        "decile_row_count": len(decile_rows_all),
        "risk_coverage_row_count": len(risk_rows_all),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_hip": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
    }

    metadata_path = output_dir / "experiment4.metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nExperiment 4 extraction complete.")
    print(f"Exact metrics:     {exact_path}")
    print(f"Ranking metrics:   {score_path}")
    print(f"Deciles:           {decile_path}")
    print(f"Risk coverage:     {risk_path}")
    print(f"Metadata:          {metadata_path}")


if __name__ == "__main__":
    main()
