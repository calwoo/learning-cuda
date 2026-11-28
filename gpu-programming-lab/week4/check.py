"""Check the Week 4 copy and transpose kernels against PyTorch."""

import argparse
import os

import torch

from transpose import TILE_SHAPES, copy_kernel, launch, transpose_kernel


SHAPES = ((1, 1), (1, 33), (33, 1), (32, 64), (17, 31), (37, 65))


def check(exercise: str, device: str) -> None:
    kernel = copy_kernel if exercise == "copy" else transpose_kernel
    count = 0
    for height, width in SHAPES:
        src = torch.arange(height * width, device=device, dtype=torch.float32)
        src = src.reshape(height, width)
        expected = src if exercise == "copy" else src.T
        for tile in TILE_SHAPES:
            out = torch.full(expected.shape, float("nan"), device=device, dtype=src.dtype)
            launch(kernel, src, out, tile)
            try:
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
            except AssertionError as error:
                raise AssertionError(
                    f"{exercise} failed for input {(height, width)} and tile {tile}"
                ) from error
            count += 1
    print(f"{exercise}: all {count} checks passed on {device}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exercise", choices=("copy", "transpose"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    if args.device == "cpu" and not interpreting:
        parser.error("Set TRITON_INTERPRET=1 before running CPU checks.")
    if args.device == "cuda" and (interpreting or not torch.cuda.is_available()):
        parser.error("CUDA checks require a CUDA-enabled PyTorch build and interpreter mode off.")
    check(args.exercise, args.device)


if __name__ == "__main__":
    main()
