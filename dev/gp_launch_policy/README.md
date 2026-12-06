# Genetic-programming search for kernel launch policies

Tooling used to evolve the CUDA launch policy in `src/liger_kernel/ops/rms_norm.py`
(`_use_block_rms_norm_forward`, `_rms_norm_backward_launch_config`).

An individual is a small program tree mapping a problem shape to a launch config:

    node := Leaf(config) | Leaf(BASE) | If(feature <= threshold, node, node)

Features are `log2(n_cols)`, `log2(n_rows)`, `log2(n_rows / sm_count)`, element size,
`log2(row bytes)` and the power-of-two padding ratio. Leaves pick row vs. blocked kernel,
`BLOCK_ROW`, `num_warps` and the backward grid size, or `BASE` (keep the existing heuristic).
Fitness is the geometric-mean time ratio against the existing heuristic on training shapes,
with a strong penalty on any per-shape regression beyond 3% and a parsimony term. The GP uses
tournament selection, subtree crossover, point/threshold/hoist/subtree mutation and elitism.
Hidden sizes 896, 2560, 5120 and 12288 are held out for model selection.

1. `measure.py out.jsonl [kernel,...]` (GPU): times every candidate config per shape with
   `triton.testing.do_bench` (L2 flushed). `COLS` / `ROWS` env vars override the sweep.
2. `gp.py out.jsonl rms_norm bwd 0,1,2,3` (CPU): evolves trees against the timing table and
   prints the selected policy as Python. `POP` / `GENS` env vars set population and generations.
3. `verify.py correct|bench` (GPU): differential test and CUDA-graph A/B benchmark of the
   patched op against a copy of the original file at `/workspace/rms_norm_orig.py`.

Timings used for the committed policy came from an RTX 4090 (sm_89, torch 2.10, triton 3.6).
The thresholds were rounded to `BLOCK_SIZE` boundaries; on every measured shape the rounded
version makes the same choice as the evolved tree.
