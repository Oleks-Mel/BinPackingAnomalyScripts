#!/usr/bin/env python3
"""Run other bin packing algorithms on the Section 3.2 sequences tau and tau'.

Companion to verify_lower_bound.py and lower_bound_proof.md (same folder).
The proof shows that First Fit and Best Fit use (3K+1)T + 1 bins on
tau = <1/2, P^T> and (4K+1)T bins on tau' = P^T. This script measures the
same ratio A(tau')/A(tau) for other algorithms:

  online, Any Fit   ff First Fit, bf Best Fit, awf Almost Worst Fit,
                    wf Worst Fit, lf Last Fit, rf Random Fit
  online, bounded   nf Next Fit, n2f, n3f, ... Next-k Fit
  offline           ffd First Fit Decreasing, bfd Best Fit Decreasing

commands:
  summary  (default) The ratio for one period (T = 1) and in the long run
           (T -> infinity), for several K. For the deterministic online
           algorithms both numbers are exact for every eps in (0, 1/40):
           eps is kept symbolic, and each run stops once the state of the
           bins repeats from one period to the next (as in
           verify_lower_bound.py prove). Random Fit (mean over seeds) and
           the offline algorithms are simulated at one eps, with the long
           run approximated by a large T.
  counts   Bin counts for concrete K, T and eps, exact rational arithmetic.

examples:
  python3 compare_algorithms.py
  python3 compare_algorithms.py summary -K 1,2,5,10,20,50 --alg awf wf lf --detail
  python3 compare_algorithms.py summary -K 1-6 --alg n3f n5f n7f n9f n11f
  python3 compare_algorithms.py counts -K 10 -T 1,10,100 --alg all --seeds 20
  python3 compare_algorithms.py counts -K 3 -T 50 --alg wf lf --csv wf_lf.csv

Algorithm details: ties go to the lowest-numbered bin. Almost Worst Fit uses
the bin with the second most free space among those the item fits in (the
only one, if there is one). Next-k Fit keeps the k most recently opened bins
open, uses First Fit among them, and closes the oldest when it must open a
new bin while k are open. Random Fit chooses uniformly among the bins the
item fits in.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from fractions import Fraction

from verify_lower_bound import (EPS_LIMIT, Affine, parse_eps, parse_ints,
                                period, sequences, to_integers)

ANY_FIT = {"ff": "First Fit", "bf": "Best Fit", "awf": "Almost Worst Fit",
           "wf": "Worst Fit", "lf": "Last Fit", "rf": "Random Fit"}
OFFLINE = {"ffd": "First Fit Decreasing", "bfd": "Best Fit Decreasing"}
ALL = ["ff", "bf", "awf", "wf", "lf", "rf", "nf", "n2f", "n3f", "ffd", "bfd"]


def next_k(alg):
    """'nf' -> 1, 'n3f' -> 3, anything else -> None."""
    if alg == "nf":
        return 1
    match = re.fullmatch(r"n(\d+)f", alg)
    return int(match.group(1)) if match and int(match.group(1)) >= 1 else None


def name_of(alg):
    if alg in ANY_FIT:
        return ANY_FIT[alg]
    if alg in OFFLINE:
        return OFFLINE[alg]
    return "Next Fit" if alg == "nf" else f"Next-{next_k(alg)} Fit"


def is_exact(alg):
    """Deterministic and online: the long run can be found symbolically."""
    return alg not in OFFLINE and alg != "rf"


# ---------------------------------------------------------------------------
# Algorithms
# ---------------------------------------------------------------------------

def first_fit(fits, free, rng):
    return fits[0]


def last_fit(fits, free, rng):
    return fits[-1]


def best_fit(fits, free, rng):
    best = fits[0]
    for j in fits[1:]:
        if free[j] < free[best]:
            best = j
    return best


def worst_fit(fits, free, rng):
    worst = fits[0]
    for j in fits[1:]:
        if free[j] > free[worst]:
            worst = j
    return worst


def almost_worst_fit(fits, free, rng):
    if len(fits) == 1:
        return fits[0]
    emptiest = worst_fit(fits, free, rng)
    return worst_fit([j for j in fits if j != emptiest], free, rng)


def random_fit(fits, free, rng):
    return rng.choice(fits)


CHOOSE = {"ff": first_fit, "bf": best_fit, "awf": almost_worst_fit,
          "wf": worst_fit, "lf": last_fit, "rf": random_fit}


class AnyFit:
    """An Any Fit algorithm: an item opens a new bin only if it fits in no
    open bin; otherwise the rule picks one of the bins it fits in.

    floor: no item is smaller, so a bin with less free space can never take
    another item and is no longer searched (it still counts as a bin).
    """

    def __init__(self, alg, capacity, floor, rng=None):
        self.choose, self.capacity, self.floor, self.rng = CHOOSE[alg], capacity, floor, rng
        self.free, self.live = [], []

    @property
    def bins(self):
        return len(self.free)

    def add(self, size):
        fits = [j for j in self.live if size <= self.free[j]]
        if fits:
            j = self.choose(fits, self.free, self.rng)
        else:
            j = len(self.free)
            self.free.append(self.capacity)
            self.live.append(j)
        self.free[j] = self.free[j] - size
        if self.free[j] < self.floor:
            self.live.remove(j)

    def state(self):
        """All later decisions depend only on this: the free space of the
        bins that can still take an item, in bin order."""
        return tuple(self.free[j] for j in self.live)


class NextKFit:
    """Next-k Fit: only the k most recently opened bins are open. An item
    goes into the lowest-numbered open bin it fits in. If it fits in none,
    the oldest open bin is closed (when k are open) and a new bin is opened.
    Next Fit is k = 1."""

    def __init__(self, k, capacity, floor):
        self.k, self.capacity, self.floor = k, capacity, floor
        self.free, self.open = [], []

    @property
    def bins(self):
        return len(self.free)

    def add(self, size):
        for j in self.open:
            if size <= self.free[j]:
                break
        else:
            if len(self.open) == self.k:
                self.open.pop(0)
            j = len(self.free)
            self.free.append(self.capacity)
            self.open.append(j)
        self.free[j] = self.free[j] - size

    def state(self):
        """The open bins, in order; one that can take no more items is None."""
        return tuple(self.free[j] if self.free[j] >= self.floor else None for j in self.open)


def make(alg, capacity, floor, rng=None):
    if alg in CHOOSE:
        return AnyFit(alg, capacity, floor, rng)
    if next_k(alg):
        return NextKFit(next_k(alg), capacity, floor)
    raise ValueError(f"unknown algorithm {alg!r}")


def count(alg, items, seed=0):
    """Number of bins alg uses on a list of (name, size) pairs, capacity 1."""
    scaled, D = to_integers(items)
    sizes = [size for _, size in scaled]
    if alg in OFFLINE:  # sort, then run the online rule
        sizes.sort(reverse=True)
        alg = alg[:-1]
    packer = make(alg, D, min(sizes), random.Random(seed))
    for size in sizes:
        packer.add(size)
    return packer.bins


# ---------------------------------------------------------------------------
# Exact long-run behaviour (deterministic online algorithms)
# ---------------------------------------------------------------------------

class Growth:
    """Bins after t periods for every t, from a run whose state after
    period j repeated the state after period i < j."""

    def __init__(self, counts, i, j):
        self.counts, self.i, self.j = counts, i, j

    def at(self, T):
        if T < len(self.counts):
            return self.counts[T]
        q, r = divmod(T - self.i, self.j - self.i)
        return self.counts[self.i + r] + q * (self.counts[self.j] - self.counts[self.i])

    @property
    def per_period(self):
        """Bins per period in the long run."""
        return Fraction(self.counts[self.j] - self.counts[self.i], self.j - self.i)


def long_run(alg, K, lo=Fraction(0), hi=EPS_LIMIT, max_periods=60):
    """Exact counts of alg on tau and tau', for every eps in (lo, hi), as
    {'tau': Growth, "tau'": Growth}. counts[t] is the number of bins after
    t periods (for tau, including the bin of the first item 1/2).

    The run keeps eps symbolic (Affine), so every decision is checked to be
    the same for all eps in the interval; DependsOnEps is raised otherwise.
    Once the state repeats, every later period repeats the same steps.
    """
    if not is_exact(alg):
        raise ValueError(f"{alg} is not a deterministic online algorithm")
    eps = Affine.eps(lo, hi)
    P = [size for _, size in period(K, eps)]
    floor = min(P)
    result = {}
    for which, start in (("tau", [Fraction(1, 2) + 0 * eps]), ("tau'", [])):
        packer = make(alg, 1 + 0 * eps, floor)
        counts, states = [], []
        while not states or states[-1] not in states[:-1]:
            if len(states) > max_periods:
                raise RuntimeError(f"{which}: state did not repeat in {max_periods} periods")
            for size in (P if states else start):
                packer.add(size)
            counts.append(packer.bins)
            states.append(packer.state())
        result[which] = Growth(counts, states.index(states[-1]), len(states) - 1)
    return result


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def simulated(alg, K, T, eps, seeds):
    """Mean bins on tau and tau' over the seeds (one run unless Random Fit)."""
    tau, tau_prime = sequences(K, T, eps)
    runs = range(seeds if alg == "rf" else 1)
    return (Fraction(sum(count(alg, tau, seed) for seed in runs), len(runs)),
            Fraction(sum(count(alg, tau_prime, seed) for seed in runs), len(runs)))


def run_summary(algs, Ks, eps, long_T, seeds, detail):
    one, far, notes = {}, {}, []
    for alg in algs:
        for K in Ks:
            if is_exact(alg):
                g = long_run(alg, K)
                tau, tau_prime = g["tau"], g["tau'"]
                one[alg, K] = Fraction(tau_prime.at(1), tau.at(1))
                far[alg, K] = tau_prime.per_period / tau.per_period
                if detail:
                    notes.append(
                        f"{name_of(alg):<18} K = {K:<3} T = 1: {tau.at(1)} -> {tau_prime.at(1)} "
                        f"bins;  long run, bins per period: tau {tau.per_period}, "
                        f"tau' {tau_prime.per_period}")
            else:
                a, b = simulated(alg, K, 1, eps, seeds)
                one[alg, K] = b / a
                a, b = simulated(alg, K, long_T, eps, seeds)
                far[alg, K] = b / a

    width = max(len(name_of(alg)) for alg in algs) + 2
    for title, table in (("one period, T = 1", one),
                         ("long run, T -> infinity", far)):
        print(f"\nA(tau') / A(tau), {title}")
        head = f"{'algorithm':<{width}}" + "".join(f"{'K=' + str(K):>9}" for K in Ks)
        print(head)
        print("-" * len(head))
        for alg in algs:
            mark = "" if is_exact(alg) else " *"
            print(f"{name_of(alg) + mark:<{width}}"
                  + "".join(f"{float(table[alg, K]):>9.4f}" for K in Ks))
    print("\nRows without * are exact for every eps in (0, 1/40) (eps kept symbolic).")
    if any(not is_exact(alg) for alg in algs):
        print(f"* simulated at eps = {eps}; the long run is T = {long_T}"
              + (f"; Random Fit is the mean over {seeds} seeds." if "rf" in algs else "."))
    print("Reference: (4K+1)/(3K+2) = " + ", ".join(
        f"{(4 * K + 1) / (3 * K + 2):.4f}" for K in Ks)
        + " and (4K+1)/(3K+1) = " + ", ".join(f"{(4 * K + 1) / (3 * K + 1):.4f}" for K in Ks)
        + f" for K = {', '.join(map(str, Ks))}.")
    if notes:
        print()
        print("\n".join(notes))


# ---------------------------------------------------------------------------
# counts
# ---------------------------------------------------------------------------

def run_counts(algs, Ks, Ts, epsilons, seeds, csv_path):
    tau_prime_label = "A(tau')"
    head = (f"{'K':>4} {'T':>5}  {'eps':<9} {'algorithm':<21} {'A(tau)':>9} "
            f"{tau_prime_label:>9}  ratio")
    print(head)
    print("-" * len(head))
    rows = []
    for eps in epsilons:
        for K in Ks:
            for T in Ts:
                for alg in algs:
                    a, b = simulated(alg, K, T, eps, seeds)
                    note = f"  (mean of {seeds} seeds)" if alg == "rf" else ""
                    show = (lambda v: f"{float(v):>9.1f}") if alg == "rf" else (lambda v: f"{int(v):>9}")
                    print(f"{K:>4} {T:>5}  {str(eps):<9} {name_of(alg):<21} {show(a)} {show(b)}"
                          f"  {float(b / a):.6f}{note}")
                    value = float if alg == "rf" else int  # Random Fit: means over seeds
                    rows.append({"K": K, "T": T, "eps": str(eps), "algorithm": alg,
                                 "bins_tau": value(a), "bins_tau_prime": value(b),
                                 "ratio": f"{float(b / a):.6f}"})
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {csv_path}")


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def parse_algs(values):
    algs = []
    for value in values:
        for alg in (ALL if value == "all" else [value]):
            if alg not in ANY_FIT and alg not in OFFLINE and not next_k(alg):
                raise SystemExit(f"unknown algorithm {alg!r}: use {', '.join(ALL)}, "
                                 "n<k>f (e.g. n5f) or all")
            if alg not in algs:
                algs.append(alg)
    return algs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    summary = sub.add_parser("summary", help="ratio for T = 1 and T -> infinity, per K")
    summary.add_argument("-K", type=parse_ints, default=[1, 2, 3, 5, 10, 20],
                         help="chain lengths (default 1,2,3,5,10,20)")
    summary.add_argument("--alg", nargs="+", default=["all"],
                         help="algorithms, or all (default all)")
    summary.add_argument("--eps", type=parse_eps, default=Fraction(1, 100),
                         help="eps for the simulated rows (default 1/100)")
    summary.add_argument("--long-T", type=int, default=100,
                         help="T standing in for the long run in simulated rows (default 100)")
    summary.add_argument("--seeds", type=int, default=10, help="Random Fit runs (default 10)")
    summary.add_argument("--detail", action="store_true",
                         help="also print bin counts and long-run bins per period")

    counts = sub.add_parser("counts", help="bin counts for concrete K, T and eps")
    counts.add_argument("-K", type=parse_ints, default=[10], help="chain lengths (default 10)")
    counts.add_argument("-T", type=parse_ints, default=[1, 10, 100],
                        help="numbers of periods (default 1,10,100)")
    counts.add_argument("--eps", type=parse_eps, nargs="+", default=[Fraction(1, 100)],
                        help="values of eps (default 1/100)")
    counts.add_argument("--alg", nargs="+", default=["all"], help="algorithms, or all")
    counts.add_argument("--seeds", type=int, default=10, help="Random Fit runs (default 10)")
    counts.add_argument("--csv", metavar="FILE", help="also write the results to FILE")

    args = parser.parse_args(argv)
    if args.command == "counts":
        run_counts(parse_algs(args.alg), args.K, args.T, args.eps, args.seeds, args.csv)
    elif args.command == "summary":
        run_summary(parse_algs(args.alg), args.K, args.eps, args.long_T, args.seeds, args.detail)
    else:
        run_summary(ALL, [1, 2, 3, 5, 10, 20], Fraction(1, 100), 100, 10, False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
