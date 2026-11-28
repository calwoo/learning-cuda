import triton
import triton.language as tl


TILE_SHAPES = ((8, 32), (16, 16), (32, 8), (32, 32))


@triton.jit
def copy_kernel(
    src_ptr, dst_ptr, height, width,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS))[:, None]
    cols = (tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS))[None, :]
    offsets = rows * width + cols
    mask = (rows < height) & (cols < width)
    values = tl.load(src_ptr + offsets, mask=mask, other=0.0)
    tl.store(dst_ptr + offsets, values, mask=mask)


@triton.jit
def transpose_kernel(
    src_ptr, dst_ptr, height, width,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    # TODO: Load a masked tile from the input with shape (height, width).
    # TODO: Map each input position to its destination in (width, height).
    # TODO: Store the tile with the corresponding output mask.
    pass


def launch(kernel, src, dst, tile):
    """Launch either kernel over input tiles."""
    height, width = src.shape
    block_rows, block_cols = tile
    grid = (triton.cdiv(height, block_rows), triton.cdiv(width, block_cols))
    kernel[grid](src, dst, height, width, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols)
