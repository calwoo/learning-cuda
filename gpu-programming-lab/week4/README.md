# Week 4: Coalescing, tiling, and bandwidth

[Back to the curriculum](../README.md) · [Week 3](../week3/README.md)

**Goal:** Write an out-of-place Triton transpose and compare its effective bandwidth with a contiguous copy.

## 1. Predict the access pattern

Read *Programming Massively Parallel Processors*, fourth edition, §§5.1–5.5 on memory locality and §6.1 on coalescing. Then compare the copy, naive transpose, and shared-memory transpose in NVIDIA's article. Focus on how each version groups addresses for loads and stores. [PMPP](https://www.oreilly.com/library/view/programming-massively-parallel/9780323984638/) · [An Efficient Matrix Transpose in CUDA C/C++](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/)

Draw a `3 × 5` input matrix and a `5 × 3` output. Trace consecutive input columns across one row. Where do those values land in the output, and how far apart are their output addresses in elements?

## 2. Implement and check the transpose

Open [transpose.py](transpose.py). The copy kernel provides a worked example of 2D indexing. The transpose uses the same input-space grid. Read a tile from the contiguous input and write it into a contiguous output of shape `width × height`. Derive the destination offset for each valid input coordinate. Keep the store addresses, values, and mask aligned if you rearrange the axes of the tile.

From the repository root in PowerShell, run:

```powershell
conda activate cuda
cd gpu-programming-lab/week4
$env:TRITON_INTERPRET = '1'
python -B check.py copy
python -B check.py transpose
```

The transpose check should pass after you fill in the starter. The checker compares against PyTorch and covers exact and partial tiles, single rows, single columns, and rectangular inputs. In a supported CUDA environment, clear `TRITON_INTERPRET` and pass `--device cuda` to check compiled kernels.

## 3. Measure and explain

On a supported GPU with CUDA-enabled PyTorch and Triton, run [benchmark.py](benchmark.py) from this directory with `TRITON_INTERPRET` unset.

```bash
python -B benchmark.py
```

The runner checks both outputs before timing, measures median kernel latency on preallocated device tensors, and reports effective GB/s. It counts one read and one write per input element, so `GB/s = 2 × numel × bytes_per_element / (milliseconds × 10^6)`. This is useful bytes per second. Hardware traffic can differ because of caching and how the requests are grouped. [Triton benchmark API](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html)

- [ ] Record copy and transpose results for each tile shape and input size.
- [ ] Explain which access direction is contiguous for each kernel and how changing the tile shape affects the comparison.
- [ ] If you change the transpose strategy, repeat the correctness check and benchmark against your first implementation.

**Milestone:** Review your Week 2 vector operations, Week 3 broadcasting and stencil, and Week 4 transpose as a small set of reusable Triton kernels. Keep the accuracy results and device measurements with the exercises.
