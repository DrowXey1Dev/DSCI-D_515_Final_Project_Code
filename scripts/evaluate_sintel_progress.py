from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


#---PROJECT-PATH(s)---#

PROJECT = Path(__file__).resolve().parents[1]

SEA_RAFT = PROJECT / "src" / "SEA-RAFT"

SEA_RAFT_CORE = SEA_RAFT / "core"

SINTEL_ROOT = (
    SEA_RAFT
    / "datasets"
    / "Sintel"
)


#make the unmodified SEA-RAFT implementation importable
sys.path.insert(0, str(SEA_RAFT))
sys.path.insert(0, str(SEA_RAFT_CORE))

#---COMPATIBILITY-LAYER---#


from searaft_compat import (
    apply_numpy_flo_compatibility_patch,
)

apply_numpy_flo_compatibility_patch()

#---IMPORT-ORIGINAL-SEA-RAFT-IMPLEMENTATION---#

import datasets

from config.parser import parse_args
#we DO NOT reimplement SEA-RAFT's inference algorithm. The line below imports author's original calc_flow() directly from evaluate.py
from evaluate import calc_flow
#same with this, these use the actual network and checkpoint loader
from raft import RAFT
from utils.utils import load_ckpt

#---VALIDATION---#

@torch.no_grad()
def validate_sintel(
    args: argparse.Namespace,
    model: torch.nn.Module,
) -> dict[str, float]:
    """
    Evaluate SEA-RAFT on the MPI-Sintel training split.

    The model inference and optical-flow calculation come directly
    from SEA-RAFT.

    This wrapper adds:
      - NumPy .flo compatibility
      - configurable DataLoader worker count
      - progress bars
      - running EPE
      - elapsed-time reporting
    """

    results: dict[str, float] = {}

    for dstype in ("clean", "final"):

        print()
        print("=" * 70)
        print(f"Evaluating Sintel {dstype}")
        print("=" * 70)

        dataset = datasets.MpiSintel(
            split="training",
            dstype=dstype,
            root=str(SINTEL_ROOT),
        )

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            pin_memory=False,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        )

        print(f"Samples:      {len(dataset)}")
        print(f"Batches:      {len(loader)}")
        print(f"Batch size:   {args.batch_size}")
        print(f"Data workers: {args.num_workers}")
        print()

        epe_list = np.array(
            [],
            dtype=np.float32,
        )

        px1_list = np.array(
            [],
            dtype=np.float32,
        )

        px3_list = np.array(
            [],
            dtype=np.float32,
        )

        px5_list = np.array(
            [],
            dtype=np.float32,
        )

        start_time = time.perf_counter()

        progress = tqdm(
            loader,
            total=len(loader),
            desc=f"Sintel {dstype}",
            unit="batch",
            dynamic_ncols=True,
        )

        for data_blob in progress:

            image1, image2, flow_gt, valid = [
                tensor.cuda(
                    non_blocking=True,
                )
                for tensor in data_blob
            ]

            flow, info = calc_flow(
                args,
                model,
                image1,
                image2,
            )

            epe_map = torch.sum(
                (flow - flow_gt) ** 2,
                dim=1,
            ).sqrt()

            px1 = (
                (epe_map < 1.0)
                .float()
                .mean(dim=[1, 2])
                .cpu()
                .numpy()
            )

            px3 = (
                (epe_map < 3.0)
                .float()
                .mean(dim=[1, 2])
                .cpu()
                .numpy()
            )

            px5 = (
                (epe_map < 5.0)
                .float()
                .mean(dim=[1, 2])
                .cpu()
                .numpy()
            )

            batch_epe = (
                epe_map
                .mean(dim=[1, 2])
                .cpu()
                .numpy()
            )

            epe_list = np.append(
                epe_list,
                batch_epe,
            )

            px1_list = np.append(
                px1_list,
                px1,
            )

            px3_list = np.append(
                px3_list,
                px3,
            )

            px5_list = np.append(
                px5_list,
                px5,
            )

            running_epe = float(
                np.mean(epe_list)
            )

            progress.set_postfix(
                EPE=f"{running_epe:.4f}",
            )

        elapsed = (
            time.perf_counter()
            - start_time
        )

        final_epe = float(
            np.mean(epe_list)
        )

        px1_error = 100.0 * (
            1.0 - float(np.mean(px1_list))
        )

        px3_error = 100.0 * (
            1.0 - float(np.mean(px3_list))
        )

        px5_error = 100.0 * (
            1.0 - float(np.mean(px5_list))
        )

        results[dstype] = final_epe

        print()
        print(f"Sintel {dstype} complete")
        print(f"EPE:       {final_epe:.6f}")
        print(f">1px:      {px1_error:.3f}%")
        print(f">3px:      {px3_error:.3f}%")
        print(f">5px:      {px5_error:.3f}%")
        print(f"Time:      {elapsed:.2f} seconds")
        print(
            f"Throughput: "
            f"{len(dataset) / elapsed:.2f} pairs/sec"
        )

    return results

#---PROGRAM-ENTRY-POINT---#

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an unmodified SEA-RAFT model on MPI-Sintel "
            "with progress reporting and local compatibility fixes."
        )
    )

    parser.add_argument(
        "--cfg",
        required=True,
        type=str,
        help="SEA-RAFT JSON configuration file.",
    )

    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="SEA-RAFT checkpoint.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Evaluation batch size. Default: 8.",
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "PyTorch DataLoader workers. "
            "Default: 0 for maximum compatibility."
        ),
    )

    args = parse_args(parser)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot access a CUDA/HIP GPU."
        )

    print()
    print("SEA-RAFT Sintel reproduction")
    print("--------------------------------")
    print(f"PyTorch:    {torch.__version__}")
    print(f"HIP:        {torch.version.hip}")
    print(
        f"GPU:        "
        f"{torch.cuda.get_device_name(0)}"
    )
    print(f"Checkpoint: {args.model}")
    print(f"Config:     {args.cfg}")

    args.gpus = [0]

    print()
    print("Constructing SEA-RAFT model...")

    model = RAFT(args)

    print("Loading checkpoint...")

    load_ckpt(
        model,
        args.model,
    )

    print("Moving model to GPU...")

    model = model.cuda()

    model.eval()

    results = validate_sintel(
        args,
        model,
    )

    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    print(
        f"Sintel Clean EPE: "
        f"{results['clean']:.6f}"
    )

    print(
        f"Sintel Final EPE: "
        f"{results['final']:.6f}"
    )


if __name__ == "__main__":
    main()