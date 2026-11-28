import triton
import triton.language as tl


@triton.jit
def image_blur_kernel(
    image_ptr, out_ptr, height, width,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS))[:, None]
    cols = (tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS))[None, :]
    output_mask = (rows < height) & (cols < width)

    total = tl.full((BLOCK_ROWS, BLOCK_COLS), 0.0, tl.float32)
    count = tl.full((BLOCK_ROWS, BLOCK_COLS), 0, tl.int32)
    for dy in tl.static_range(-1, 2):
        neighbor_rows = rows + dy
        valid_rows = (neighbor_rows >= 0) & (neighbor_rows < height)
        for dx in tl.static_range(-1, 2):
            neighbor_cols = cols + dx
            valid_cols = (neighbor_cols >= 0) & (neighbor_cols < width)
            neighbor_mask = output_mask & valid_rows & valid_cols
            neighbor_offsets = neighbor_rows * width + neighbor_cols
            total += tl.load(image_ptr + neighbor_offsets, mask=neighbor_mask, other=0.0)
            count += neighbor_mask.to(tl.int32)

    # Every valid pixel includes itself. Clamp the count in padded lanes.
    mean = total / tl.maximum(count, 1)
    tl.store(out_ptr + rows * width + cols, mean, mask=output_mask)
