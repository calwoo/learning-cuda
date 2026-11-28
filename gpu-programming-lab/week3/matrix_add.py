import triton
import triton.language as tl


@triton.jit
def matrix_add_kernel(
    a_ptr, b_ptr, out_ptr,
    height, width,
    a_stride_row, a_stride_col,
    b_stride_row, b_stride_col,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS))[:, None]
    cols = (tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS))[None, :]
    mask = (rows < height) & (cols < width)

    a_offsets = rows * a_stride_row + cols * a_stride_col
    b_offsets = rows * b_stride_row + cols * b_stride_col
    a = tl.load(a_ptr + a_offsets, mask=mask, other=0.0)
    b = tl.load(b_ptr + b_offsets, mask=mask, other=0.0)
    tl.store(out_ptr + rows * width + cols, a + b, mask=mask)
