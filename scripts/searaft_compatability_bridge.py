from __future__ import annotations

import numpy as np


FLOW_MAGIC = 202021.25


def apply_numpy_flo_compatibility_patch() -> None:
    """
    This script patches SEA-RAFT's Middlebury .flo reader in memory.

    Purpose:
    ---------------
    SEA-RAFT's original readFlow() reads width and height with
    np.fromfile(..., count=1), which returns a one-element NumPy array.

    Older NumPy versions allowed:

        int(array([1024]))

    Modern NumPy rejects that implicit conversion.

    This replacement performs the same file reading but explicitly extracts
    the scalar values with .item().

    Important!!!!:
    ---------
    This modifies only the imported Python module in the current process.
    It does NOT modify any files inside src/SEA-RAFT. 
    """

    from utils import frame_utils

    def read_flow_compatible(filename: str) -> np.ndarray:
        with open(filename, "rb") as file:
            magic_array = np.fromfile(
                file,
                dtype=np.float32,
                count=1,
            )

            if magic_array.size != 1:
                raise ValueError(
                    f"Could not read .flo magic number: {filename}"
                )

            magic = float(magic_array.item())

            if magic != FLOW_MAGIC:
                raise ValueError(
                    f"Invalid .flo magic number in {filename}: "
                    f"{magic}"
                )

            width_array = np.fromfile(
                file,
                dtype=np.int32,
                count=1,
            )

            height_array = np.fromfile(
                file,
                dtype=np.int32,
                count=1,
            )

            if width_array.size != 1 or height_array.size != 1:
                raise ValueError(
                    f"Could not read .flo dimensions: {filename}"
                )

            width = int(width_array.item())
            height = int(height_array.item())

            expected_values = 2 * width * height

            data = np.fromfile(
                file,
                dtype=np.float32,
                count=expected_values,
            )

            if data.size != expected_values:
                raise ValueError(
                    f"Incomplete .flo file: {filename}. "
                    f"Expected {expected_values} values, "
                    f"found {data.size}."
                )

            return np.resize(
                data,
                (height, width, 2),
            )

    frame_utils.readFlow = read_flow_compatible

    print(
        "Applied runtime NumPy compatibility patch "
        "for SEA-RAFT .flo reader."
    )