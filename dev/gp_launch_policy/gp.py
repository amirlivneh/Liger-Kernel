"""Genetic programming over launch-policy decision trees.

An individual is a program tree:
    node := Leaf(cfg) | Leaf(BASE) | If(feature <= threshold, node, node)
It maps a problem shape (n_rows, n_cols, dtype) to a kernel launch config.
Fitness = geometric-mean speedup over the current Liger heuristic on the training shapes
(looked up in a GPU-measured timing table), minus a parsimony penalty on tree size.
Held-out hidden sizes form a validation set used for model selection.

usage: gp.py table.jsonl kernel pass [seed]
"""

import json
import math
import os
import random
import sys

from collections import defaultdict

SM = int(os.environ.get("SM_COUNT", 128))  # streaming multiprocessors of the measured GPU (RTX 4090)
FEATURES = ["log2_cols", "log2_rows", "log2_rows_per_sm", "elem_bytes", "log2_row_bytes", "pad_ratio"]
VAL_COLS = {896, 2560, 5120, 12288}
FAIL_RATIO = 10.0
PARSIMONY = 0.0015
MAX_DEPTH = 5


def next_pow2(n):
    return 1 << (n - 1).bit_length()


def feats(n_rows, n_cols, dtype):
    eb = 2 if dtype == "bf16" else 4
    return {
        "log2_cols": math.log2(n_cols),
        "log2_rows": math.log2(n_rows),
        "log2_rows_per_sm": math.log2(n_rows / SM),
        "elem_bytes": eb,
        "log2_row_bytes": math.log2(n_cols * eb),
        "pad_ratio": next_pow2(n_cols) / n_cols,
    }


def baseline_cfg(kernel, pas, n_rows, n_cols):
    """Current Liger launch choice (calculate_settings + dispatch in the op)."""
    BS = next_pow2(n_cols)
    nw = 32 if BS >= 32768 else 16 if BS >= 8192 else 8 if BS >= 2048 else 4
    if kernel == "rms_norm":
        block = not (BS > 256 or n_rows < 4096 * 8)
        if pas == "fwd":
            return ("block", 16, nw) if block else ("row", nw)
        return ("block", 16, 1, nw) if block else ("row", 1, nw)
    if kernel == "layer_norm":
        return (nw,) if pas == "fwd" else (1, nw)
    raise KeyError(kernel)


# ---------------------------------------------------------------- trees
class Leaf:
    __slots__ = ("cfg",)

    def __init__(self, cfg):
        self.cfg = cfg  # tuple or "BASE"

    def eval(self, f):
        return self.cfg

    def size(self):
        return 1

    def depth(self):
        return 0

    def copy(self):
        return Leaf(self.cfg)

    def nodes(self):
        yield self


class If:
    __slots__ = ("feat", "thr", "lo", "hi")

    def __init__(self, feat, thr, lo, hi):
        self.feat, self.thr, self.lo, self.hi = feat, thr, lo, hi

    def eval(self, f):
        return (self.lo if f[self.feat] <= self.thr else self.hi).eval(f)

    def size(self):
        return 1 + self.lo.size() + self.hi.size()

    def depth(self):
        return 1 + max(self.lo.depth(), self.hi.depth())

    def copy(self):
        return If(self.feat, self.thr, self.lo.copy(), self.hi.copy())

    def nodes(self):
        yield self
        yield from self.lo.nodes()
        yield from self.hi.nodes()


def replace(root, target, new):
    if root is target:
        return new
    if isinstance(root, If):
        root.lo = replace(root.lo, target, new)
        root.hi = replace(root.hi, target, new)
    return root


# ---------------------------------------------------------------- problem
class Problem:
    def __init__(self, rows, kernel, pas):
        self.kernel, self.pas = kernel, pas
        self.t = defaultdict(dict)  # shape -> cfg -> ms
        for r in rows:
            if r["kernel"] == kernel and r["pas"] == pas and r["ms"] is not None:
                self.t[(r["dtype"], r["n_rows"], r["n_cols"])][tuple(r["cfg"])] = r["ms"]
        self.shapes = sorted(self.t)
        self.cfgs = sorted({c for d in self.t.values() for c in d}, key=str)
        self.base = {}
        self.f = {}
        for s in self.shapes:
            dt, nr, nc = s
            self.f[s] = feats(nr, nc, dt)
            self.base[s] = self.t[s][baseline_cfg(kernel, pas, nr, nc)]
        self.train = [s for s in self.shapes if s[2] not in VAL_COLS]
        self.val = [s for s in self.shapes if s[2] in VAL_COLS]
        self.thr = {k: sorted({round(v[k], 3) for v in self.f.values()}) for k in FEATURES}
        # thresholds = midpoints between observed feature values
        self.thr = {k: [(a + b) / 2 for a, b in zip(v, v[1:])] or v for k, v in self.thr.items()}

    def ms(self, tree, s):
        cfg = tree.eval(self.f[s])
        if cfg == "BASE":
            return self.base[s]
        return self.t[s].get(cfg, self.base[s] * FAIL_RATIO)

    def log_ratio(self, tree, shapes):
        return sum(math.log(self.ms(tree, s) / self.base[s]) for s in shapes) / len(shapes)

    def speedup(self, tree, shapes):
        return math.exp(-self.log_ratio(tree, shapes))

    def time_weighted(self, tree, shapes):
        return sum(self.base[s] for s in shapes) / sum(self.ms(tree, s) for s in shapes)

    def worst(self, tree, shapes):
        return min(self.base[s] / self.ms(tree, s) for s in shapes)

    def oracle(self, shapes):
        return math.exp(-sum(math.log(min(self.t[s].values()) / self.base[s]) for s in shapes) / len(shapes))


# ---------------------------------------------------------------- GP operators
class GP:
    def __init__(
        self,
        prob,
        rng,
        pop=int(os.environ.get("POP", 1500)),
        gens=int(os.environ.get("GENS", 250)),
    ):
        self.p, self.rng, self.npop, self.gens = prob, rng, pop, gens
        self.leaves = ["BASE"] + prob.cfgs

    def rand_leaf(self):
        return Leaf(self.rng.choice(self.leaves))

    def rand_tree(self, d):
        if d == 0 or self.rng.random() < 0.3:
            return self.rand_leaf()
        ft = self.rng.choice(FEATURES)
        return If(ft, self.rng.choice(self.p.thr[ft]), self.rand_tree(d - 1), self.rand_tree(d - 1))

    def fitness(self, t, shapes=None):
        # lower is better: mean log time ratio + strong guardrail on per-shape regressions + parsimony.
        lrs = [math.log(self.p.ms(t, s) / self.p.base[s]) for s in (shapes or self.p.train)]
        tol = math.log(1.03)  # measurement-noise tolerance
        excess = [max(0.0, x - tol) for x in lrs]
        return sum(lrs) / len(lrs) + 2.0 * sum(excess) / len(excess) + 0.5 * max(excess) + PARSIMONY * t.size()

    def mutate(self, t):
        t = t.copy()
        node = self.rng.choice(list(t.nodes()))
        r = self.rng.random()
        if isinstance(node, Leaf):
            if r < 0.5 and isinstance(node.cfg, tuple):
                # neighbour move: change one gene of the config tuple
                near = [
                    c for c in self.p.cfgs if len(c) == len(node.cfg) and sum(a != b for a, b in zip(c, node.cfg)) == 1
                ]
                node.cfg = self.rng.choice(near) if near else self.rng.choice(self.leaves)
            elif r < 0.85:
                node.cfg = self.rng.choice(self.leaves)
            else:
                t = replace(t, node, self.rand_tree(2))
        else:
            if r < 0.4:  # threshold shift
                th = self.p.thr[node.feat]
                i = min(range(len(th)), key=lambda j: abs(th[j] - node.thr))
                node.thr = th[max(0, min(len(th) - 1, i + self.rng.choice([-1, 1])))]
            elif r < 0.6:
                node.feat = self.rng.choice(FEATURES)
                node.thr = self.rng.choice(self.p.thr[node.feat])
            elif r < 0.8:  # hoist (anti-bloat)
                t = replace(t, node, self.rng.choice([node.lo, node.hi]))
            else:
                t = replace(t, node, self.rand_tree(3))
        return t if t.depth() <= MAX_DEPTH else self.rand_leaf()

    def crossover(self, a, b):
        a = a.copy()
        na = self.rng.choice(list(a.nodes()))
        nb = self.rng.choice(list(b.nodes())).copy()
        a = replace(a, na, nb)
        return a if a.depth() <= MAX_DEPTH else self.mutate(a)

    def tournament(self, scored, k=3):
        return min(self.rng.sample(scored, k), key=lambda x: x[0])[1]

    def run(self, log=None):
        pop = [Leaf("BASE")] + [self.rand_tree(self.rng.randint(1, 4)) for _ in range(self.npop - 1)]
        best = None
        for g in range(self.gens):
            scored = sorted(((self.fitness(t), t) for t in pop), key=lambda x: x[0])
            if best is None or scored[0][0] < best[0]:
                best = scored[0]
            if log and (g % 10 == 0 or g == self.gens - 1):
                t = scored[0][1]
                log(
                    f"gen {g:3d} fit={scored[0][0]:+.4f} train={self.p.speedup(t, self.p.train):.4f}x "
                    f"val={self.p.speedup(t, self.p.val):.4f}x size={t.size()}"
                )
            nxt = [s[1] for s in scored[:6]]  # elitism
            while len(nxt) < self.npop:
                r = self.rng.random()
                if r < 0.6:
                    nxt.append(self.crossover(self.tournament(scored), self.tournament(scored)))
                elif r < 0.9:
                    nxt.append(self.mutate(self.tournament(scored)))
                else:
                    nxt.append(self.rand_tree(3))
            pop = nxt
        return best[1], scored


def to_python(t, indent="    "):
    def expr(feat):
        return {
            "log2_cols": "math.log2(n_cols)",
            "log2_rows": "math.log2(n_rows)",
            "log2_rows_per_sm": "math.log2(n_rows / sm_count)",
            "elem_bytes": "elem_bytes",
            "log2_row_bytes": "math.log2(n_cols * elem_bytes)",
            "pad_ratio": "triton.next_power_of_2(n_cols) / n_cols",
        }[feat]

    def rec(n, ind):
        if isinstance(n, Leaf):
            return f"{ind}return {n.cfg!r}\n"
        return (
            f"{ind}if {expr(n.feat)} <= {n.thr:.4g}:\n"
            + rec(n.lo, ind + indent)
            + f"{ind}else:\n"
            + rec(n.hi, ind + indent)
        )

    return rec(t, indent)


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(sys.argv[1])]
    kernel, pas = sys.argv[2], sys.argv[3]
    seeds = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2,3").split(",")]
    prob = Problem(rows, kernel, pas)
    print(f"{kernel}/{pas}: {len(prob.train)} train shapes, {len(prob.val)} val shapes, {len(prob.cfgs)} configs")
    print(f"oracle (per-shape best config): train {prob.oracle(prob.train):.4f}x  val {prob.oracle(prob.val):.4f}x")
    cands = []
    for sd in seeds:
        gp = GP(prob, random.Random(sd))
        best, scored = gp.run(log=lambda m: print(f"[seed {sd}] {m}", flush=True))
        cands += [best] + [s[1] for s in scored[:30]]
    # model selection: guardrailed objective on validation shapes (unseen hidden sizes), tie-break on all shapes
    final = min(cands, key=lambda t: (round(gp.fitness(t, prob.val), 4), gp.fitness(t, prob.shapes)))
    allS = prob.shapes
    print("\n=== selected policy ===")
    print(to_python(final))
    print(
        f"geomean speedup  train {prob.speedup(final, prob.train):.4f}x  val {prob.speedup(final, prob.val):.4f}x  "
        f"all {prob.speedup(final, allS):.4f}x"
    )
    print(f"time-weighted    all {prob.time_weighted(final, allS):.4f}x   worst-shape {prob.worst(final, allS):.3f}x")
    json.dump(
        {
            "kernel": kernel,
            "pas": pas,
            "code": to_python(final),
            "train": prob.speedup(final, prob.train),
            "val": prob.speedup(final, prob.val),
            "all": prob.speedup(final, allS),
            "tw": prob.time_weighted(final, allS),
            "worst": prob.worst(final, allS),
        },
        open(f"policy_{kernel}_{pas}.json", "w"),
    )
