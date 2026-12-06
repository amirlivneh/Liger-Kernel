"""Differential correctness + live A/B benchmark: original rms_norm.py vs evolved launch policy.

Run on the GPU with the modified repo installed and the original file at /workspace/rms_norm_orig.py.
"""

import importlib.util
import itertools
import math
import sys

import torch

import liger_kernel.ops.rms_norm as NEW

spec = importlib.util.spec_from_file_location("rms_norm_orig", "/workspace/rms_norm_orig.py")
OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)
mode = sys.argv[1]
torch.manual_seed(0)


def run(mod, x, w, dy, offset, cm, in_place):
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True) if w is not None else None
    y = mod.LigerRMSNormFunction.apply(x, w, 1e-6, offset, cm, in_place, None)
    y.backward(dy.clone())
    return y, x.grad, (w.grad if w is not None else None)


if mode == "correct":
    cols = [33, 64, 96, 123, 128, 200, 256, 384, 512, 640, 1000, 1024, 1536, 2047, 2048, 2304, 4096]
    rows = [7, 1000, 40000]
    n = bad = 0
    for nc, nr, dt, (cm, off), in_place, affine in itertools.product(
        cols,
        rows,
        [torch.bfloat16, torch.float32],
        [("llama", 0.0), ("gemma", 1.0), ("none", 0.0)],
        [True, False],
        [True, False],
    ):
        if nr == 40000 and (nc > 512 or not affine):
            continue
        x = torch.randn(nr, nc, device="cuda", dtype=dt)
        w = torch.randn(nc, device="cuda", dtype=dt) if affine else None
        dy = torch.randn_like(x)
        a = run(OLD, x, w, dy, off, cm, in_place)
        b = run(NEW, x, w, dy, off, cm, in_place)
        tol = dict(atol=1e-4, rtol=1e-4) if dt == torch.float32 else dict(atol=5e-2, rtol=2e-2)
        for name, p, q in zip(["y", "dx", "dw"], a, b):
            if p is None:
                continue
            n += 1
            # dW sums over rows, so allow a row-count-scaled tolerance for its reduction-order change
            t = dict(tol) if name != "dw" else dict(atol=tol["atol"] * math.sqrt(nr), rtol=tol["rtol"])
            if not torch.allclose(p.float(), q.float(), **t):
                bad += 1
                print("MISMATCH", name, nc, nr, dt, cm, in_place, affine, (p.float() - q.float()).abs().max().item())
    print(f"checked {n} tensors, {bad} mismatches")

else:  # bench: CUDA-graph timing (no host overhead), forward and backward ops separately, unseen shapes
    from triton.testing import do_bench_cudagraph

    shapes = [
        (nr, nc)
        for nr in (4096, 16384, 131072)
        for nc in (64, 96, 128, 192, 384, 640, 1280, 2048, 2304, 4096)
        if nr * nc <= 2**27
    ]
    print(
        f"{'dtype':8s} {'cm':5s} {'rows':>7s} {'cols':>5s} | fwd old/new us speedup | bwd(in_place) old/new us speedup"
        f" | bwd(out-of-place) speedup"
    )
    L = {"fwd": [], "bwd": [], "bwd_oop": []}
    for dt, cm in [(torch.bfloat16, "llama"), (torch.float32, "llama"), (torch.bfloat16, "gemma")]:
        for nr, nc in shapes:
            x = torch.randn(nr, nc, device="cuda", dtype=dt)
            w = torch.randn(nc, device="cuda", dtype=dt)
            dy = torch.randn_like(x)
            r = {}
            for tag, mod in (("old", OLD), ("new", NEW)):
                _, X, RSTD, BS, nw, cmi = mod.rms_norm_forward(x, w, 1e-6, 0.0, cm, None)
                dyw = dy.clone()
                f = lambda: mod.rms_norm_forward(x, w, 1e-6, 0.0, cm, None)
                b = lambda: mod.rms_norm_backward(dyw, X, w, RSTD, 0.0, cmi, BS, nw, True, None)
                bo = lambda: mod.rms_norm_backward(dy, X, w, RSTD, 0.0, cmi, BS, nw, False, None)
                r[tag] = [do_bench_cudagraph(fn, rep=40, return_mode="median") for fn in (f, b, bo)]
            sp = [o / n for o, n in zip(r["old"], r["new"])]
            for k, v in zip(L, sp):
                L[k].append(math.log(v))
            print(
                f"{str(dt)[6:]:8s} {cm:5s} {nr:7d} {nc:5d} | {r['old'][0] * 1e3:6.1f} {r['new'][0] * 1e3:6.1f} {sp[0]:5.3f}x"
                f" | {r['old'][1] * 1e3:7.1f} {r['new'][1] * 1e3:7.1f} {sp[1]:5.3f}x | {sp[2]:5.3f}x",
                flush=True,
            )
    for k, v in L.items():
        print(
            f"GEOMEAN {k:8s} {math.exp(sum(v) / len(v)):.4f}x  min {math.exp(min(v)):.3f}x  max {math.exp(max(v)):.3f}x"
        )
