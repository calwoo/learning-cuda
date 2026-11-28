import triton
import triton.language as tl


@triton.jit
def row_broadcast_kernel(
    x_ptr, bias_ptr, out_ptr, height, width,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    # TODO: Map this program to a 2D tile of the contiguous input.
    # TODO: Load the matrix tile and the bias slice with appropriate masks.
    # TODO: Broadcast the bias across rows and store valid output elements.
    pass
