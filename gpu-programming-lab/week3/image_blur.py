import triton
import triton.language as tl


@triton.jit
def image_blur_kernel(
    image_ptr, out_ptr, height, width,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    # TODO: Map this program to a 2D tile of output pixels.
    # TODO: Accumulate the sum and count of valid neighbors for every pixel.
    # TODO: Store the neighborhood mean for each in-bounds output pixel.
    pass
