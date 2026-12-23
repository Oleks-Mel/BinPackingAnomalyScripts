#!/usr/bin/env python3
"""Test the First Fit deletion anomaly; the First Fit counterpart of
bf_deletion_anomaly.py.

sigma  = (1/2, P^T)      expected FF(sigma)  = (3K+1)T + 1
sigma' = P^T             expected FF(sigma') = (4K+1)T

All arithmetic is exact: items are built as Fractions, then scaled to
integers by the LCM of their denominators. The period P is built by
bf_deletion_anomaly.period, so keep the two files in the same folder.

Usage:
    python3 ff_deletion_anomaly.py            # full sweep
    python3 ff_deletion_anomaly.py --quick    # small sweep
    python3 ff_deletion_anomaly.py --K 10 --T 100
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from math import lcm

from bf_deletion_anomaly import fmt_table, period


# --------------------------------------------------------------------------
# First Fit simulators
# --------------------------------------------------------------------------
def first_fit_reference(seq, C=1):
    """Plain O(n * bins) First Fit: the lowest-numbered bin the item fits in."""
    levels = []
    for x in seq:
        for i, l in enumerate(levels):
            if l + x <= C:
                levels[i] += x
                break
        else:
            levels.append(x)
    return levels


def first_fit_fast(seq: list[int], C: int):
    """Exact First Fit on integer sizes, O(n log n).

    A max-tree over n bin slots holds each slot's free space; slots not yet
    opened have free space C. The lowest-numbered slot with free space >= x
    is the bin First Fit uses, and it is a new bin exactly when no opened bin
    fits. Fit test is level + x <= C.

    Returns (levels, counts): per-bin final level and item count.
    """
    n = len(seq)
    size = 1
    while size < n:
        size *= 2
    tree = [0] * (2 * size)
    for i in range(n):
        tree[size + i] = C
    for i in range(size - 1, 0, -1):
        tree[i] = max(tree[2 * i], tree[2 * i + 1])

    counts = [0] * n
    opened = 0
    for x in seq:
        # Descend to the leftmost leaf with free space >= x. One always
        # exists: there are n slots and at most n - 1 have been used.
        i = 1
        while i < size:
            i = 2 * i if tree[2 * i] >= x else 2 * i + 1
        b = i - size
        if b == opened:
            opened += 1
        counts[b] += 1
        tree[i] -= x
        i //= 2
        while i:
            m = max(tree[2 * i], tree[2 * i + 1])
            if tree[i] == m:
                break
            tree[i] = m
            i //= 2

    levels = [C - tree[size + b] for b in range(opened)]
    return levels, counts[:opened]


# --------------------------------------------------------------------------
# One experiment
# --------------------------------------------------------------------------
def run_case(args):
    K, T, eps_num, eps_den, lead_num, lead_den = args
    eps = F(eps_num, eps_den)
    lead = F(lead_num, lead_den)
    P = period(eps, K)

    # Structural checks on P
    s = F(1, 4) + eps
    assert len(P) == 8 * K + 2
    assert sum(P) == 3 * K + 1
    assert min(P) == s
    assert all(0 < p < 1 for p in P)

    D = lcm(*(p.denominator for p in P + [lead]))
    Pi = [int(p * D) for p in P]
    assert all(F(v, D) == p for v, p in zip(Pi, P))
    lead_i = int(lead * D)

    sig_p = Pi * T
    sig = [lead_i] + sig_p

    t0 = time.perf_counter()
    lv, ct = first_fit_fast(sig, D)
    lvp, ctp = first_fit_fast(sig_p, D)
    dt = time.perf_counter() - t0

    ff, ffp = len(lv), len(lvp)
    exp, expp = (3 * K + 1) * T + 1, (4 * K + 1) * T

    # Invariants: in sigma' every bin holds exactly 2 items and is sealed
    s_i = int(s * D)
    sealed_ok = all(c == 2 for c in ctp) and all(D - l < s_i for l in lvp)
    # In sigma (with the canonical 1/2 lead) exactly 2 bins are not full:
    # bin 1 = {1/2, s} and the last chain bin
    not_full = sum(1 for l in lv if l != D)

    return dict(
        K=K, T=T, eps=f"1/{eps_den}", lead=f"{lead_num}/{lead_den}",
        items=len(sig), ff=ff, ffp=ffp, exp=exp, expp=expp,
        sealed_ok=sealed_ok, not_full=not_full, secs=dt,
        ok=(ff == exp and ffp == expp),
    )


# --------------------------------------------------------------------------
# Cross-check fast simulator against the reference on small inputs
# --------------------------------------------------------------------------
def cross_check():
    rng = random.Random(1)
    n = 0
    for K in (2, 3, 4):
        for eps in (F(1, 100), F(1, 200)):
            for T in (1, 2, 5):
                P = period(eps, K)
                for seq in ([F(1, 2)] + P * T, P * T):
                    ref = first_fit_reference(seq)
                    D = lcm(*(p.denominator for p in seq))
                    fast, _ = first_fit_fast([int(p * D) for p in seq], D)
                    assert [F(l, D) for l in fast] == ref, (K, eps, T)
                    n += 1
    # random inputs, to test the tree search on arbitrary packings
    for _ in range(300):
        seq = [F(rng.randint(1, 60), 60) for _ in range(rng.randint(1, 80))]
        fast, _ = first_fit_fast([int(p * 60) for p in seq], 60)
        assert [F(l, 60) for l in fast] == first_fit_reference(seq)
        n += 1
    return n


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=5,
                    help="random leading-item runs per (K, T)")
    ap.add_argument("--K", type=int, help="run a single case with this K")
    ap.add_argument("--T", type=int, help="run a single case with this T")
    args = ap.parse_args()

    if args.K is not None or args.T is not None:
        if args.K is None or args.T is None:
            ap.error("--K and --T must be given together")
        K, T = args.K, args.T
        rows, allres = [], []
        for en, ed in [(1, 100), (1, 200)]:
            r = run_case((K, T, en, ed, 1, 2))
            allres.append(r)
            rows.append([
                str(K), str(T), r["eps"], f"{r['items']:,}",
                f"{r['ff']:,}", f"{r['exp']:,}", f"{r['ffp']:,}",
                f"{r['expp']:,}", f"{r['ffp'] - r['ff']:,}",
                f"{r['ffp'] / r['ff']:.6f}", f"{(4*K+1)/(3*K+1):.6f}",
                str(r["not_full"]), "yes" if r["sealed_ok"] else "NO",
                "PASS" if r["ok"] else "FAIL", f"{r['secs']:.1f}",
            ])
        print(fmt_table(rows, ["K", "T", "eps", "items in σ", "FF(σ)",
                               "expected", "FF(σ′)", "expected", "extra bins",
                               "ratio", "(4K+1)/(3K+1)", "non-full bins σ",
                               "σ′ sealed pairs", "result", "secs"]))
        sys.exit(0 if all(r["ok"] and r["sealed_ok"] for r in allres) else 1)

    t0 = time.perf_counter()
    n = cross_check()
    print(f"Cross-check: fast simulator == reference on {n} sequences "
          f"({time.perf_counter() - t0:.1f}s)\n")

    if args.quick:
        Ks, Ts = [2, 3, 7], [10, 100]
    else:
        Ks, Ts = [2, 3, 7, 20, 50, 100], [10, 100, 1000]
    epss = [(1, 100), (1, 200)]

    # Part 1: canonical leading item 1/2, full grid
    cases = [(K, T, en, ed, 1, 2) for K in Ks for T in Ts for en, ed in epss]
    # Part 2: repeated runs with random leading items in [0.25, 0.65]
    rng = random.Random(2026)
    rcases = []
    for K in Ks:
        for T in (Ts[-1],):
            for _ in range(args.seeds):
                d = 1000
                rcases.append((K, T, 1, 100, rng.randint(250, 650), d))

    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run_case, cases))
        rres = list(ex.map(run_case, rcases))

    rows = []
    for r in res:
        K, T = r["K"], r["T"]
        rows.append([
            str(K), str(T), r["eps"], f"{r['items']:,}",
            f"{r['ff']:,}", f"{r['exp']:,}", f"{r['ffp']:,}", f"{r['expp']:,}",
            f"{r['ffp'] - r['ff']:,}",
            f"{r['ffp'] / r['ff']:.4f}", f"{(4*K+1)/(3*K+1):.4f}",
            str(r["not_full"]), "yes" if r["sealed_ok"] else "NO",
            "PASS" if r["ok"] else "FAIL", f"{r['secs']:.2f}",
        ])
    print("Part 1: leading item 1/2, all (K, T, eps)\n")
    print(fmt_table(rows, ["K", "T", "eps", "items in σ", "FF(σ)", "expected",
                           "FF(σ′)", "expected", "extra bins", "ratio",
                           "(4K+1)/(3K+1)", "non-full bins σ", "σ′ sealed pairs",
                           "result", "secs"]))

    rows = []
    for r in rres:
        rows.append([str(r["K"]), str(r["T"]), r["lead"], f"{r['ff']:,}",
                     f"{r['ffp']:,}", f"{r['ffp'] / r['ff']:.4f}",
                     "PASS" if r["ok"] else "FAIL"])
    print(f"\nPart 2: {args.seeds} runs per K with a random leading item "
          f"in [0.25, 0.65], eps = 1/100\n")
    print(fmt_table(rows, ["K", "T", "leading item", "FF(σ)", "FF(σ′)",
                           "ratio", "result"]))

    allres = res + rres
    fails = [r for r in allres if not r["ok"] or not r["sealed_ok"]]
    print(f"\n{len(allres) - len(fails)}/{len(allres)} runs matched the "
          f"predicted bin counts exactly. Total {time.perf_counter() - t0:.1f}s")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
