"""Time RoPE kernel launch configs per shape. Prints one JSON line per (shape, config)."""
import itertools, json, sys
import torch, triton
from liger_kernel.ops.rope import _triton_rope

dev = torch.cuda.get_device_name()
# (n_qh, n_kh, hd): Llama-3 8B/70B, Qwen2.5-7B/32B, Mistral, Llama-2 7B MHA, Gemma, Phi-3 MHA 96
HEADS = [(32, 8, 128), (64, 8, 128), (28, 4, 128), (40, 8, 128), (32, 32, 128), (8, 4, 256), (16, 8, 64), (32, 32, 96)]
TOKENS = [(1, 1024), (1, 4096), (4, 4096), (1, 16384), (8, 4096)]
DTYPES = [torch.bfloat16, torch.float32]
WARPS = [1, 2, 4, 8, 16]
STAGES = [1, 2, 3]
quick = "--quick" in sys.argv

def launch(q, k, cos, sin, bs, sl, nqh, nkh, hd, bwd, w, s):
    pq, pk = triton.next_power_of_2(nqh), triton.next_power_of_2(nkh)
    prd = triton.next_power_of_2(hd)
    _triton_rope[(bs * sl,)](q, q.stride(1), k, k.stride(1), cos, cos.stride(-2), sin, sin.stride(-2),
        sl, bs, 1, nqh, nkh, hd, pq, pk, prd, prd, hd, BLOCK_SIZE=max(pq, pk), BACKWARD_PASS=bwd,
        num_warps=w, num_stages=s)

for (nqh, nkh, hd), (bs, sl), dt in itertools.product(HEADS, TOKENS, DTYPES):
    if quick and (bs, sl) != (1, 4096):
        continue
    q = torch.randn(bs, sl, nqh, hd, device="cuda", dtype=dt)
    k = torch.randn(bs, sl, nkh, hd, device="cuda", dtype=dt)
    cos = torch.randn(1, sl, hd, device="cuda", dtype=dt)
    sin = torch.randn(1, sl, hd, device="cuda", dtype=dt)
    nbytes = 2 * (q.numel() + k.numel()) * q.element_size()
    for bwd in (False, True):
        for w, s in itertools.product(WARPS, STAGES):
            try:
                f = lambda: launch(q, k, cos, sin, bs, sl, nqh, nkh, hd, bwd, w, s)
                f()
                ms = triton.testing.do_bench_cudagraph(f, rep=50)
            except Exception as e:
                ms = None
            print(json.dumps(dict(op="rope", dev=dev, nqh=nqh, nkh=nkh, hd=hd, bs=bs, sl=sl, dtype=str(dt)[6:],
                bwd=bwd, warps=w, stages=s, ms=ms, gbps=(nbytes / ms / 1e6 if ms else None))), flush=True)
    del q, k
    torch.cuda.empty_cache()
