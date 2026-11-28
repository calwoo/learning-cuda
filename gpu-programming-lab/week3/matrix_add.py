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
    # TODO: Map program axes 0 and 1 to this tile's rows and columns.
    # TODO: Build 2D offsets using each input's own strides and mask both edges.
    # TODO: Add the inputs and store to the contiguous output.
    pass
