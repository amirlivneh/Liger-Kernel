"""Time LayerNorm forward/backward launch configs per shape. One JSON line per (shape, config)."""
import itertools, json, math, sys
import torch, triton
from liger_kernel.ops.layer_norm import _layer_norm_forward_kernel, _layer_norm_backward_kernel

dev = torch.cuda.get_device_name()
sm = torch.cuda.get_device_properties(0).multi_processor_count
COLS = [768, 1024, 2048, 3072, 4096, 5120, 8192, 12288, 16384]
ROWS = [2048, 8192, 32768]
DTYPES = [torch.bfloat16, torch.float32]
WARPS = [1, 2, 4, 8, 16, 32]
GRID_MULT = [1, 2, 4, 8]

def fwd(X, W, B, Y, M, R, bsz, w, s):
    n, c = X.shape
    _layer_norm_forward_kernel[(n,)](Y, Y.stride(0), X, X.stride(0), W, W.stride(0), B, B.stride(0),
        M, M.stride(0), R, R.stride(0), c, 1e-5, BLOCK_SIZE=bsz, num_warps=w, num_stages=s)

def bwd(dY, X, W, M, R, DX, bsz, w, s, gm):
    n, c = X.shape
    g = sm * gm
    rpp = math.ceil(n / g)
    g = math.ceil(n / rpp)
    DW = torch.empty((g, c), dtype=torch.float32, device="cuda")
    DB = torch.empty((g, c), dtype=torch.float32, device="cuda")
    _layer_norm_backward_kernel[(g,)](X, X.stride(0), W, M, M.stride(0), R, R.stride(0), DX, DX.stride(0),
        DW, DW.stride(0), DB, DB.stride(0), dY, dY.stride(0), n, c, rows_per_program=rpp, BLOCK_SIZE=bsz,
        num_warps=w, num_stages=s)
    DW.sum(0); DB.sum(0)

for c, n, dt in itertools.product(COLS, ROWS, DTYPES):
    bsz = triton.next_power_of_2(c)
    X = torch.randn(n, c, device="cuda", dtype=dt); dY = torch.randn_like(X); Y = torch.empty_like(X); DX = torch.empty_like(X)
    W = torch.randn(c, device="cuda", dtype=dt); B = torch.randn(c, device="cuda", dtype=dt)
    M = torch.empty(n, device="cuda"); R = torch.empty(n, device="cuda")
    fwd(X, W, B, Y, M, R, bsz, 4, 1)
    base = dict(op="layer_norm", dev=dev, sm=sm, cols=c, rows=n, dtype=str(dt)[6:])
    for w, s in itertools.product(WARPS, [1, 2]):
        try:
            ms = triton.testing.do_bench_cudagraph(lambda: fwd(X, W, B, Y, M, R, bsz, w, s), rep=50)
        except Exception:
            ms = None
        print(json.dumps(dict(base, kind="fwd", warps=w, stages=s, ms=ms)), flush=True)
    for w, s, gm in itertools.product(WARPS, [1, 2], GRID_MULT):
        try:
            ms = triton.testing.do_bench_cudagraph(lambda: bwd(dY, X, W, M, R, DX, bsz, w, s, gm), rep=50)
        except Exception:
            ms = None
        print(json.dumps(dict(base, kind="bwd", warps=w, stages=s, grid_mult=gm, ms=ms)), flush=True)
    del X, dY, Y, DX
    torch.cuda.empty_cache()
