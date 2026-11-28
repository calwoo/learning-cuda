"""Check Week 3 Triton kernels against PyTorch on rectangular inputs."""

import argparse
import os

import torch
import torch.nn.functional as F
import triton

from image_blur import image_blur_kernel
from matrix_add import matrix_add_kernel
from row_broadcast import row_broadcast_kernel


SHAPES = ((1, 1), (1, 19), (19, 1), (16, 32), (17, 31), (33, 65))
TILE_SHAPES = ((8, 16), (16, 8))


def cases(exercise, device):
    for height, width in SHAPES:
        x = torch.randn(height, width, device=device)
        if exercise == "matrix_add":
            y = torch.randn_like(x)
            a_t = torch.randn(width, height, device=device).T
            b_slice = torch.randn(2 * height, 3 * width, device=device)[1::2, 1::3]
            yield "contiguous", (x, y), x + y
            yield "transposed A", (a_t, y), a_t + y
            yield "sliced B", (x, b_slice), x + b_slice
        elif exercise == "row_broadcast":
            bias = torch.randn(width, device=device)
            yield "broadcast", (x, bias), x + bias
        else:
            expected = F.avg_pool2d(
                x[None, None], 3, stride=1, padding=1, count_include_pad=False
            )[0, 0]
            yield "random image", (x,), expected

    if exercise == "image_blur":
        constant = torch.full((5, 9), 3.0, device=device)
        yield "constant image", (constant,), constant
        image = torch.arange(1, 10, device=device, dtype=torch.float32).reshape(3, 3)
        expected = torch.tensor(
            [[3.0, 3.5, 4.0], [4.5, 5.0, 5.5], [6.0, 6.5, 7.0]], device=device
        )
        yield "3 by 3 example", (image,), expected


def check(exercise: str, device: str) -> None:
    torch.manual_seed(42)
    count = 0
    for label, inputs, expected in cases(exercise, device):
        height, width = expected.shape
        for block_rows, block_cols in TILE_SHAPES:
            # NaNs make a missing store fail the comparison.
            out = torch.full((height, width), float("nan"), device=device)
            grid = (triton.cdiv(height, block_rows), triton.cdiv(width, block_cols))
            tile = {"BLOCK_ROWS": block_rows, "BLOCK_COLS": block_cols}

            if exercise == "matrix_add":
                a, b = inputs
                matrix_add_kernel[grid](
                    a, b, out, height, width, *a.stride(), *b.stride(), **tile
                )
            elif exercise == "row_broadcast":
                row_broadcast_kernel[grid](*inputs, out, height, width, **tile)
            else:
                image_blur_kernel[grid](*inputs, out, height, width, **tile)

            try:
                torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
            except AssertionError as error:
                raise AssertionError(
                    f"{exercise} failed for {label}, shape {(height, width)}, "
                    f"tile {(block_rows, block_cols)}"
                ) from error
            count += 1

    print(f"{exercise}: all {count} checks passed on {device}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exercise", choices=("matrix_add", "row_broadcast", "image_blur"))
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
