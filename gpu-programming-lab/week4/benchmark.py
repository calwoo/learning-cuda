"""Compare median kernel latency and effective bandwidth on an NVIDIA GPU."""

import os
from functools import partial

import torch
from triton.testing import do_bench

from transpose import TILE_SHAPES, copy_kernel, launch, transpose_kernel


BENCHMARK_SHAPES = ((1024, 1024), (2049, 3073))


def main() -> None:
    if os.environ.get("TRITON_INTERPRET") == "1" or not torch.cuda.is_available():
        raise SystemExit("Use CUDA-enabled PyTorch on a supported GPU with TRITON_INTERPRET unset.")

    print(f"GPU: {torch.cuda.get_device_name()}")
    print("input       tile    kernel      median ms       GB/s")
    for height, width in BENCHMARK_SHAPES:
        src = torch.randn(height, width, device="cuda", dtype=torch.float32)
        moved_bytes = 2 * src.numel() * src.element_size()
        for name, kernel, expected in (
            ("copy", copy_kernel, src),
            ("transpose", transpose_kernel, src.T),
        ):
            out = torch.empty(expected.shape, device=src.device, dtype=src.dtype)
            for tile in TILE_SHAPES:
                out.fill_(float("nan"))
                run = partial(launch, kernel, src, out, tile)
                run()
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                milliseconds = do_bench(run, return_mode="median")
                gb_per_second = moved_bytes / (milliseconds * 1e6)
                shape_label = f"{height}x{width}"
                tile_label = f"{tile[0]}x{tile[1]}"
                print(f"{shape_label:<12}{tile_label:<8}{name:<12}{milliseconds:9.4f}{gb_per_second:11.2f}")


if __name__ == "__main__":
    main()
