# Week 3: Multidimensional tensors and addressing

[Back to the curriculum](../README.md) · [Week 2](../week2/README.md)

**Goal:** Map each Triton program to a 2D tile. Derive pointer offsets from tensor strides and mask accesses at the edges of a rectangular input.

## 1. Trace a tile by hand

Read *Programming Massively Parallel Processors*, fourth edition, §§3.1–3.3 on multidimensional grids, thread mapping, and image blur. Revisit masks in the Triton vector-add tutorial. [PMPP Chapter 3](https://www.oreilly.com/library/view/programming-massively-parallel/9780323984638/xhtml/Ch003_47-68_B9780323912310000045.xhtml) · [Triton Tutorial 1](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)

This week's runner uses program axis 0 for rows and axis 1 for columns. For a `5 × 9` matrix and `4 × 4` tiles, derive the launch grid. Then find the valid elements and their row-major offsets in program `(1, 2)`.

**Check:** The grid is `(2, 3)`. Program `(1, 2)` starts at row 4, column 8. Its only valid element is at flat offset 44 for a contiguous matrix. For a view with element strides `(18, 2)`, that same logical element is at offset 88 from the view's first element.

## 2. Complete Triton Puzzles 3–6

Open the [local Triton Puzzles notebook](../Triton-Puzzles/Triton-Puzzles.ipynb) with **Python (cuda)**. In the configured environment, start at the import cell. [Open in Colab](https://colab.research.google.com/github/gpu-mode/Triton-Puzzles/blob/main/Triton-Puzzles.ipynb)

- [ ] **3. Outer Vector Add.** Turn two vectors into a tile using broadcasting.
- [ ] **4. Outer Vector Add Block.** Tile along both axes and mask the two edges independently.
- [ ] **5. Fused Outer Multiplication.** Compute the outer product and apply ReLU before storing.
- [ ] **6. Fused Outer Multiplication – Backwards.** Use the forward values and upstream gradient to derive the gradient the puzzle requests.

## 3. Implement three kernels

1. [Matrix addition](matrix_add.py) adds two `height × width` inputs. Use separate row and column strides for each input. Start with contiguous inputs, then make the same code work for transposed and sliced views. Strides are in elements, and each input pointer already points to the view's first element. The output is contiguous.
2. [Row broadcasting](row_broadcast.py) adds the same length-`width` bias vector to each row of a contiguous matrix. Load bias values using only the column indices and broadcast them across rows.
3. [Box blur](image_blur.py) averages each pixel's 3×3 neighborhood in a contiguous single-channel image. Include only neighbors inside the image and divide by their count. Write to a separate output buffer. Guard the output tile and each shifted input coordinate.

## 4. Check correctness

From the repository root in PowerShell, run:

```powershell
conda activate cuda
cd gpu-programming-lab/week3
$env:TRITON_INTERPRET = '1'
python -B check.py matrix_add
python -B check.py row_broadcast
python -B check.py image_blur
```

The starter kernels need their TODOs filled in before they pass. The checker uses PyTorch references and includes single-row and single-column inputs, exact tiles, partial tiles, and non-square tiles. The matrix addition check includes transposed and sliced inputs. The blur check includes a constant image and a 3×3 hand-checkable example. In a supported GPU environment with CUDA-enabled PyTorch, clear `TRITON_INTERPRET` and pass `--device cuda`.

Before moving on, explain how the grid, offsets, and masks change when you transpose an input. Save your check results and compare tile shapes on a supported GPU if available.
