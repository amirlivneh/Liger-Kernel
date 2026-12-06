"""Measure launch-config timing tables for Liger row-wise kernels (GP fitness surrogate).

Output: JSONL rows {kernel, pass, dtype, n_rows, n_cols, cfg, ms} to argv[1].
"""

import itertools
import json
import math
import os
import sys
import time

import torch
import triton

from triton.testing import do_bench

from liger_kernel.ops import layer_norm as LN
from liger_kernel.ops import rms_norm as RMS
from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import torch_to_triton_dtype

dev = "cuda"
SM = torch.cuda.get_device_properties(0).multi_processor_count

COLS = (
    [int(x) for x in os.environ["COLS"].split(",")]
    if "COLS" in os.environ
    else [256, 512, 768, 896, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 12288, 16384]
)
ROWS = [int(x) for x in os.environ["ROWS"].split(",")] if "ROWS" in os.environ else [512, 2048, 8192, 32768, 65536]
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
NW = [1, 2, 4, 8, 16, 32]
GRID_MULT = [1, 2, 4, 8]
BROWS = [2, 4, 8, 16, 32]
MAX_TILE = 32768  # BLOCK_ROW * BLOCK_SIZE cap (registers)
LLAMA = RMS._CASTING_MODE_LLAMA.value

out = open(sys.argv[1], "a")
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None


def bench(fn):
    try:
        fn()
        torch.cuda.synchronize()
        return do_bench(fn, warmup=5, rep=20, return_mode="median")
    except Exception:  # noqa: BLE001  (OOR shared mem etc.)
        torch.cuda.synchronize()
        return None


def emit(kernel, pas, dt, n_rows, n_cols, cfg, ms):
    out.write(json.dumps(dict(kernel=kernel, pas=pas, dtype=dt, n_rows=n_rows, n_cols=n_cols, cfg=cfg, ms=ms)) + "\n")


def rms_cases(dt, n_rows, n_cols):
    dtype = DTYPES[dt]
    BS, _ = calculate_settings(n_cols)
    X = torch.randn(n_rows, n_cols, device=dev, dtype=dtype)
    W = torch.randn(n_cols, device=dev, dtype=dtype)
    Y = torch.empty_like(X)
    RSTD = torch.empty(n_rows, device=dev, dtype=torch.float32)
    dY = torch.randn_like(X)
    dX = torch.empty_like(X)
    tdt = torch_to_triton_dtype[dtype]

    def fwd_row(nw):
        return lambda: RMS._rms_norm_forward_kernel[(n_rows,)](
            Y,
            Y.stride(0),
            X,
            X.stride(0),
            W,
            W.stride(0),
            RSTD,
            RSTD.stride(0),
            n_cols,
            1e-6,
            0.0,
            LLAMA,
            elementwise_affine=True,
            BLOCK_SIZE=BS,
            num_warps=nw,
        )

    def fwd_block(br, nw):
        return lambda: RMS._block_rms_norm_forward_kernel[(triton.cdiv(n_rows, br),)](
            Y,
            Y.stride(0),
            X,
            X.stride(0),
            W,
            W.stride(0),
            RSTD,
            RSTD.stride(0),
            n_rows,
            n_cols,
            1e-6,
            0.0,
            LLAMA,
            elementwise_affine=True,
            BLOCK_SIZE=BS,
            BLOCK_ROW=br,
            num_warps=nw,
        )

    def bwd_row(g, nw):
        G = SM * g
        _dW = torch.empty((G, n_cols), device=dev, dtype=torch.float32)
        rpp = math.ceil(n_rows / G)

        def f():
            RMS._rms_norm_backward_kernel[(G,)](
                dY,
                dY.stride(0),
                dX,
                dX.stride(0),
                X,
                X.stride(0),
                tdt,
                W,
                W.stride(0),
                RSTD,
                RSTD.stride(0),
                _dW,
                _dW.stride(0),
                n_rows,
                n_cols,
                0.0,
                rpp,
                LLAMA,
                elementwise_affine=True,
                BLOCK_SIZE=BS,
                COMPUTE_DW=True,
                num_warps=nw,
            )
            _dW.sum(dim=0).to(W.dtype)

        return f

    def bwd_block(br, g, nw):
        G = SM * g
        _dW = torch.empty((G, n_cols), device=dev, dtype=torch.float32)

        def f():
            RMS._block_rms_norm_backward_kernel[(G,)](
                dY,
                dY.stride(0),
                dX,
                dX.stride(0),
                X,
                X.stride(0),
                tdt,
                W,
                W.stride(0),
                RSTD,
                RSTD.stride(0),
                _dW,
                _dW.stride(0),
                n_rows,
                n_cols,
                0.0,
                LLAMA,
                elementwise_affine=True,
                BLOCK_SIZE=BS,
                BLOCK_ROW=br,
                COMPUTE_DW=True,
                num_warps=nw,
            )
            _dW.sum(dim=0).to(W.dtype)

        return f

    # forward needs a valid RSTD for backward, run once
    fwd_row(4)()
    for nw in NW:
        yield "fwd", ["row", nw], fwd_row(nw)
    for br, nw in itertools.product(BROWS, NW[:5]):
        if br * BS <= MAX_TILE:
            yield "fwd", ["block", br, nw], fwd_block(br, nw)
    for g, nw in itertools.product(GRID_MULT, NW):
        yield "bwd", ["row", g, nw], bwd_row(g, nw)
    for br, g, nw in itertools.product(BROWS, GRID_MULT[:3], NW[:5]):
        if br * BS <= MAX_TILE:
            yield "bwd", ["block", br, g, nw], bwd_block(br, g, nw)


def ln_cases(dt, n_rows, n_cols):
    dtype = DTYPES[dt]
    BS, _ = calculate_settings(n_cols)
    X = torch.randn(n_rows, n_cols, device=dev, dtype=dtype)
    W = torch.randn(n_cols, device=dev, dtype=dtype)
    B = torch.randn(n_cols, device=dev, dtype=dtype)
    Y = torch.empty_like(X)
    Mean = torch.empty(n_rows, device=dev, dtype=torch.float32)
    RSTD = torch.empty(n_rows, device=dev, dtype=torch.float32)
    dY = torch.randn_like(X)
    DX = torch.empty_like(X)

    def fwd(nw):
        return lambda: LN._layer_norm_forward_kernel[(n_rows,)](
            Y,
            Y.stride(0),
            X,
            X.stride(0),
            W,
            W.stride(0),
            B,
            B.stride(0),
            Mean,
            Mean.stride(0),
            RSTD,
            RSTD.stride(0),
            n_cols,
            1e-6,
            BLOCK_SIZE=BS,
            num_warps=nw,
        )

    def bwd(g, nw):
        G = SM * g
        _DW = torch.empty((G, n_cols), device=dev, dtype=torch.float32)
        _DB = torch.empty((G, n_cols), device=dev, dtype=torch.float32)
        rpp = math.ceil(n_rows / G)

        def f():
            LN._layer_norm_backward_kernel[(G,)](
                X,
                X.stride(0),
                W,
                Mean,
                Mean.stride(0),
                RSTD,
                RSTD.stride(0),
                DX,
                DX.stride(0),
                _DW,
                _DW.stride(0),
                _DB,
                _DB.stride(0),
                dY,
                dY.stride(0),
                n_rows,
                n_cols,
                rows_per_program=rpp,
                BLOCK_SIZE=BS,
                COMPUTE_DW=True,
                COMPUTE_DB=True,
                num_warps=nw,
            )
            _DW.sum(dim=0).to(W.dtype)
            _DB.sum(dim=0).to(B.dtype)

        return f

    fwd(4)()
    for nw in NW:
        yield "fwd", [nw], fwd(nw)
    for g, nw in itertools.product(GRID_MULT, NW):
        yield "bwd", [g, nw], bwd(g, nw)


KERNELS = {"rms_norm": rms_cases, "layer_norm": ln_cases}
t0 = time.time()
for kname, cases in KERNELS.items():
    if only and kname not in only:
        continue
    for dt, n_cols, n_rows in itertools.product(DTYPES, COLS, ROWS):
        if n_rows * n_cols > 2**27:
            continue
        for pas, cfg, fn in cases(dt, n_rows, n_cols):
            emit(kname, pas, dt, n_rows, n_cols, cfg, bench(fn))
        out.flush()
        torch.cuda.empty_cache()
        print(f"{time.time() - t0:7.1f}s {kname} {dt} rows={n_rows} cols={n_cols}", flush=True)
print("MEASURE_DONE", flush=True)
