#!/usr/bin/env python3
"""Test the Best Fit deletion anomaly from the spec
"Best Fit deletion anomaly: construction and test spec".

sigma  = (1/2, P^T)      expected BF(sigma)  = (3K+1)T + 1
sigma' = P^T             expected BF(sigma') = (4K+1)T

All arithmetic is exact: items are built as Fractions, then scaled to
integers by the LCM of their denominators.

Usage:
    python3 bf_deletion_anomaly.py            # full sweep
    python3 bf_deletion_anomaly.py --quick    # small sweep
"""
from __future__ import annotations

import argparse
import bisect
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from math import lcm


# --------------------------------------------------------------------------
# Construction (straight from the spec)
# --------------------------------------------------------------------------
def period(eps: F, K: int) -> list[F]:
    s = F(1, 4) + eps
    a, ap = F(1, 2) - 5 * eps, F(1, 2) + 5 * eps
    b, bp = F(1, 2) - eps, F(1, 2) + eps
    eta = (F(1, 8) - 5 * eps) / K
    x = [F(1, 4) + 4 * eps + i * eta for i in range(1, K + 1)]
    y = [F(3, 4) - eps - xi for xi in x]
    P = [ap, s, a]
    for i in range(K):
        P += [x[i], y[i]]
    for i in reversed(range(K)):
        P += [y[i], x[i]]
    P += [a, ap, s] + [s, b, bp, s] * (K - 1)
    return P


# --------------------------------------------------------------------------
# Best Fit simulators
# --------------------------------------------------------------------------
def best_fit_reference(seq, C=1):
    """The O(n * bins) reference simulator from the spec."""
    levels = []
    for x in seq:
        best, bv = -1, -1
        for i, l in enumerate(levels):
            if l + x <= C and l > bv:
                best, bv = i, l
        if best < 0:
            levels.append(x)
        else:
            levels[best] += x
    return levels


def best_fit_fast(seq: list[int], C: int):
    """Exact Best Fit on integer sizes.

    Fullest bin that fits; ties go to the earliest-opened bin; fit test is
    level + x <= C. A bin whose free space is below the smallest item in the
    whole sequence can never take another item, so it is dropped from the
    search structure (it still counts as a bin).

    Returns (levels, counts): per-bin final level and item count.
    """
    min_item = min(seq)
    levels: list[int] = []
    counts: list[int] = []
    # Open, still-usable bins as keys (level, -bin_index), kept sorted.
    # The predecessor of (C - x, +inf) is the largest level <= C - x, and
    # among equal levels the largest -idx, i.e. the earliest-opened bin.
    active: list[tuple[int, int]] = []
    INF = float("inf")
    for x in seq:
        pos = bisect.bisect_right(active, (C - x, INF)) - 1
        if pos >= 0:
            lvl, negi = active.pop(pos)
            i = -negi
            lvl += x
            levels[i] = lvl
            counts[i] += 1
        else:
            i = len(levels)
            lvl = x
            levels.append(lvl)
            counts.append(1)
        if C - lvl >= min_item:
            bisect.insort(active, (lvl, -i))
    return levels, counts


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
    lv, ct = best_fit_fast(sig, D)
    lvp, ctp = best_fit_fast(sig_p, D)
    dt = time.perf_counter() - t0

    bf, bfp = len(lv), len(lvp)
    exp, expp = (3 * K + 1) * T + 1, (4 * K + 1) * T

    # Invariants: in sigma' every bin holds exactly 2 items and is sealed
    s_i = int(s * D)
    sealed_ok = all(c == 2 for c in ctp) and all(D - l < s_i for l in lvp)
    # In sigma (with the canonical 1/2 lead) exactly 3 bins are not full
    not_full = sum(1 for l in lv if l != D)

    return dict(
        K=K, T=T, eps=f"1/{eps_den}", lead=f"{lead_num}/{lead_den}",
        items=len(sig), bf=bf, bfp=bfp, exp=exp, expp=expp,
        sealed_ok=sealed_ok, not_full=not_full, secs=dt,
        ok=(bf == exp and bfp == expp),
    )


# --------------------------------------------------------------------------
# Cross-check fast simulator against the spec's reference on small inputs
# --------------------------------------------------------------------------
def cross_check():
    rng = random.Random(1)
    n = 0
    for K in (2, 3, 4):
        for eps in (F(1, 100), F(1, 200)):
            for T in (1, 2, 5):
                P = period(eps, K)
                for seq in ([F(1, 2)] + P * T, P * T):
                    ref = best_fit_reference(seq)
                    D = lcm(*(p.denominator for p in seq))
                    fast, _ = best_fit_fast([int(p * D) for p in seq], D)
                    assert [F(l, D) for l in fast] == ref, (K, eps, T)
                    n += 1
    # random inputs, to test tie-breaking and the sealed-bin pruning
    for _ in range(300):
        seq = [F(rng.randint(1, 60), 60) for _ in range(rng.randint(1, 80))]
        fast, _ = best_fit_fast([int(p * 60) for p in seq], 60)
        assert [F(l, 60) for l in fast] == best_fit_reference(seq)
        n += 1
    return n


# --------------------------------------------------------------------------
def fmt_table(rows, headers):
    w = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    line = lambda cells: "| " + " | ".join(c.rjust(w[i]) for i, c in enumerate(cells)) + " |"
    out = [line(headers), "|" + "|".join("-" * (x + 2) for x in w) + "|"]
    out += [line(r) for r in rows]
    return "\n".join(out)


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
                f"{r['bf']:,}", f"{r['exp']:,}", f"{r['bfp']:,}",
                f"{r['expp']:,}", f"{r['bfp'] - r['bf']:,}",
                f"{r['bfp'] / r['bf']:.6f}", f"{(4*K+1)/(3*K+1):.6f}",
                str(r["not_full"]), "yes" if r["sealed_ok"] else "NO",
                "PASS" if r["ok"] else "FAIL", f"{r['secs']:.1f}",
            ])
        print(fmt_table(rows, ["K", "T", "eps", "items in σ", "BF(σ)",
                               "expected", "BF(σ′)", "expected", "extra bins",
                               "ratio", "(4K+1)/(3K+1)", "non-full bins σ",
                               "σ′ sealed pairs", "result", "secs"]))
        sys.exit(0 if all(r["ok"] and r["sealed_ok"] for r in allres) else 1)

    t0 = time.perf_counter()
    n = cross_check()
    print(f"Cross-check: fast simulator == spec reference on {n} sequences "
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
            f"{r['bf']:,}", f"{r['exp']:,}", f"{r['bfp']:,}", f"{r['expp']:,}",
            f"{r['bfp'] - r['bf']:,}",
            f"{r['bfp'] / r['bf']:.4f}", f"{(4*K+1)/(3*K+1):.4f}",
            str(r["not_full"]), "yes" if r["sealed_ok"] else "NO",
            "PASS" if r["ok"] else "FAIL", f"{r['secs']:.2f}",
        ])
    print("Part 1: leading item 1/2, all (K, T, eps)\n")
    print(fmt_table(rows, ["K", "T", "eps", "items in σ", "BF(σ)", "expected",
                           "BF(σ′)", "expected", "extra bins", "ratio",
                           "(4K+1)/(3K+1)", "non-full bins σ", "σ′ sealed pairs",
                           "result", "secs"]))

    rows = []
    for r in rres:
        rows.append([str(r["K"]), str(r["T"]), r["lead"], f"{r['bf']:,}",
                     f"{r['bfp']:,}", f"{r['bfp'] / r['bf']:.4f}",
                     "PASS" if r["ok"] else "FAIL"])
    print(f"\nPart 2: {args.seeds} runs per K with a random leading item "
          f"in [0.25, 0.65], eps = 1/100\n")
    print(fmt_table(rows, ["K", "T", "leading item", "BF(σ)", "BF(σ′)",
                           "ratio", "result"]))

    allres = res + rres
    fails = [r for r in allres if not r["ok"] or not r["sealed_ok"]]
    print(f"\n{len(allres) - len(fails)}/{len(allres)} runs matched the "
          f"predicted bin counts exactly. Total {time.perf_counter() - t0:.1f}s")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
