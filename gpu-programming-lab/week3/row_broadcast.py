import triton
import triton.language as tl


@triton.jit
def row_broadcast_kernel(
    x_ptr, bias_ptr, out_ptr, height, width,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    offsets = rows[:, None] * width + cols[None, :]
    col_mask = cols < width
    mask = (rows[:, None] < height) & col_mask[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)
    tl.store(out_ptr + offsets, x + bias[None, :], mask=mask)
