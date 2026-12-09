"""Roofline survey: achieved DRAM GB/s of Liger ops (fwd+bwd) at LLM-training shapes."""
import json
import torch, triton
import liger_kernel.transformers.functional as F

dev = torch.cuda.get_device_name()
cuda = "cuda"

def bench(name, dtype, nbytes, fn):
    try:
        fn(); torch.cuda.synchronize()
        ms = triton.testing.do_bench(fn, rep=200)
        print(json.dumps(dict(op=name, dev=dev, dtype=str(dtype)[6:], ms=ms, gbps=nbytes / ms / 1e6)), flush=True)
    except Exception as e:
        print(json.dumps(dict(op=name, dev=dev, dtype=str(dtype)[6:], err=repr(e)[:200])), flush=True)

for dt in (torch.bfloat16, torch.float32):
    e = torch.tensor([], dtype=dt).element_size()
    for N, C in ((8192, 4096), (8192, 8192), (32768, 2048), (16384, 5120)):
        x = torch.randn(N, C, device=cuda, dtype=dt, requires_grad=True)
        w = torch.randn(C, device=cuda, dtype=dt, requires_grad=True)
        b = torch.randn(C, device=cuda, dtype=dt, requires_grad=True)
        dy = torch.randn(N, C, device=cuda, dtype=dt)
        nb = 5 * N * C * e
        bench(f"layer_norm N{N} C{C}", dt, nb, lambda: F.liger_layer_norm(x, w, b, 1e-5).backward(dy))
        bench(f"rms_norm N{N} C{C}", dt, nb, lambda: F.liger_rms_norm(x, w, 1e-6, in_place=False).backward(dy))
        bench(f"softmax N{N} C{C}", dt, nb, lambda: F.liger_softmax(x).backward(dy))
        alpha = torch.tensor([0.5], device=cuda, dtype=dt, requires_grad=True)
        bench(f"dyt N{N} C{C}", dt, nb, lambda: F.liger_dyt(x, alpha, w, b).backward(dy))
        del x, dy
    for N, C in ((8192, 14336), (16384, 8192)):
        a = torch.randn(N, C, device=cuda, dtype=dt, requires_grad=True)
        bb = torch.randn(N, C, device=cuda, dtype=dt, requires_grad=True)
        dy = torch.randn(N, C, device=cuda, dtype=dt)
        nb = 8 * N * C * e
        bench(f"geglu N{N} C{C}", dt, nb, lambda: F.liger_geglu(a, bb).backward(dy))
        bench(f"swiglu N{N} C{C}", dt, nb, lambda: F.liger_swiglu(a, bb).backward(dy))
        del a, bb, dy
    for N, V in ((4096, 128256), (8192, 32000), (2048, 262144)):
        x = torch.randn(N, V, device=cuda, dtype=dt, requires_grad=True)
        t = torch.randint(0, V, (N,), device=cuda)
        nb = 2 * N * V * e
        bench(f"cross_entropy N{N} V{V}", dt, nb, lambda: F.liger_cross_entropy(x, t).backward())
        y = torch.randn(N, V, device=cuda, dtype=dt).log_softmax(-1)
        xs = x.detach().log_softmax(-1).requires_grad_()
        bench(f"kl_div N{N} V{V}", dt, 3 * N * V * e, lambda: F.liger_kl_div(xs, y, "batchmean", True).backward())
        bench(f"jsd N{N} V{V}", dt, 3 * N * V * e, lambda: F.liger_jsd(xs, y).backward())
        del x, y, xs
        torch.cuda.empty_cache()
    for B, S, H, KV, D in ((1, 8192, 32, 8, 128), (4, 4096, 32, 8, 128)):
        q = torch.randn(B, H, S, D, device=cuda, dtype=dt, requires_grad=True)
        k = torch.randn(B, KV, S, D, device=cuda, dtype=dt, requires_grad=True)
        cos = torch.randn(1, S, D, device=cuda, dtype=dt); sin = torch.randn(1, S, D, device=cuda, dtype=dt)
        dq = torch.randn_like(q); dk = torch.randn_like(k)
        nb = 4 * (q.numel() + k.numel()) * e
        bench(f"rope B{B} S{S} H{H}/{KV}", dt, nb, lambda: torch.autograd.backward(F.liger_rope(q, k, cos, sin), (dq, dk)))
        del q, k, dq, dk
    torch.cuda.empty_cache()
