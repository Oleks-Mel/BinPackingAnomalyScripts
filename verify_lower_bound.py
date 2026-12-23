#!/usr/bin/env python3
"""Check the Section 3.2 lower-bound construction for First Fit and Best Fit.

Companion to lower_bound_proof.md in this folder. With bin capacity 1, an
integer K >= 1, 0 < eps < 1/40 and T >= 1 periods, Section 3.2 builds

    tau = <1/2, P^T>    and    tau' = P^T    (tau without its first item),

and lower_bound_proof.md proves that First Fit (FF) and Best Fit (BF) use

    (3K+1)T + 1 bins on tau    and    (4K+1)T bins on tau',

so the ratio tends to (4K+1)/(3K+1) as T grows, and to 4/3 as K grows.

commands:
  check   Run FF and BF with exact rational arithmetic for concrete values
          of K, T and eps, and compare the bin counts with the formulas.
  prove   For each K, run FF and BF once with eps kept symbolic. Every
          comparison the algorithm makes is checked to have the same answer
          for all eps in the interval (default 0 < eps < 1/40), so the run
          is the same for all of them; and the state between periods is
          checked to repeat, so the counts hold for every T. This proves the
          formulas for each K given; the written proof covers every K.
  trace   Print the bins of tau and tau', with item names, for a small case.

With no command, runs a short check and prove.

examples:
  python3 verify_lower_bound.py check -K 1-10 -T 1,10,100 --eps 1/100 1/1000
  python3 verify_lower_bound.py check -K 50 -T 200 --alg bf --csv bf.csv
  python3 verify_lower_bound.py prove -K 1-30
  python3 verify_lower_bound.py prove -K 3 --interval 0 1/20
  python3 verify_lower_bound.py trace -K 2 -T 2
  python3 verify_lower_bound.py trace -K 2 --eps 1/100 --alg ff

Needs Python 3.9+ and the standard library only. period, sequences, pack,
Packer and Affine can be imported for other experiments.
"""
from __future__ import annotations

import argparse
import csv
import sys
from fractions import Fraction
from math import lcm

RULES = {"ff": "First Fit", "bf": "Best Fit"}
EPS_LIMIT = Fraction(1, 40)  # the construction needs 0 < eps < 1/40


# ---------------------------------------------------------------------------
# Numbers that depend on eps
# ---------------------------------------------------------------------------

class DependsOnEps(Exception):
    """A comparison whose answer is not the same for every eps in the interval."""


class Affine:
    """The number c0 + c1*eps, where eps is only known to lie in (lo, hi).

    Sums, differences and rational multiples are exact. A comparison returns
    True or False only if that answer holds for every eps in the open
    interval (lo, hi); otherwise it raises DependsOnEps. The values at the
    two ends decide this: an affine function that is >= 0 at both ends is
    > 0 everywhere inside, unless it is identically 0.

    So if First Fit or Best Fit packs a sequence of Affine sizes without
    raising DependsOnEps, it takes the same decisions, and opens the same
    bins, for every eps in (lo, hi). `==` means equal as functions of eps.
    """

    __slots__ = ("c0", "c1", "lo", "hi")

    def __init__(self, c0, c1=0, lo=0, hi=EPS_LIMIT):
        self.c0, self.c1 = Fraction(c0), Fraction(c1)
        self.lo, self.hi = Fraction(lo), Fraction(hi)
        if not self.lo < self.hi:
            raise ValueError(f"empty interval ({lo}, {hi})")

    @classmethod
    def eps(cls, lo=0, hi=EPS_LIMIT):
        """The symbol eps itself, ranging over (lo, hi)."""
        return cls(0, 1, lo, hi)

    def at(self, eps):
        """The value for one particular eps."""
        return self.c0 + self.c1 * eps

    def sign(self):
        """1, 0 or -1: the sign of this number for every eps in (lo, hi)."""
        low, high = self.at(self.lo), self.at(self.hi)
        if low == 0 and high == 0:
            return 0
        if low >= 0 and high >= 0:
            return 1
        if low <= 0 and high <= 0:
            return -1
        raise DependsOnEps(f"the sign of {self} changes at eps = {-self.c0 / self.c1}")

    def _other(self, other):
        """(c0, c1) of other, or None if other is not a number handled here."""
        if isinstance(other, Affine):
            if (other.lo, other.hi) != (self.lo, self.hi):
                raise ValueError("Affine numbers on different eps intervals")
            return other.c0, other.c1
        if isinstance(other, (int, Fraction)):
            return Fraction(other), Fraction(0)
        return None

    def _make(self, c0, c1):
        new = object.__new__(Affine)  # skips __init__'s checks: c0, c1 are Fractions
        new.c0, new.c1, new.lo, new.hi = c0, c1, self.lo, self.hi
        return new

    def __add__(self, other):
        o = self._other(other)
        return NotImplemented if o is None else self._make(self.c0 + o[0], self.c1 + o[1])

    __radd__ = __add__

    def __sub__(self, other):
        o = self._other(other)
        return NotImplemented if o is None else self._make(self.c0 - o[0], self.c1 - o[1])

    def __rsub__(self, other):
        o = self._other(other)
        return NotImplemented if o is None else self._make(o[0] - self.c0, o[1] - self.c1)

    def __neg__(self):
        return self._make(-self.c0, -self.c1)

    def __mul__(self, k):
        if not isinstance(k, (int, Fraction)):
            return NotImplemented
        return self._make(self.c0 * k, self.c1 * k)

    __rmul__ = __mul__

    def __truediv__(self, k):
        if not isinstance(k, (int, Fraction)):
            return NotImplemented
        return self._make(self.c0 / k, self.c1 / k)

    def _compare(self, other):
        o = self._other(other)
        return None if o is None else self._make(self.c0 - o[0], self.c1 - o[1]).sign()

    def __lt__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c < 0

    def __le__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c <= 0

    def __gt__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c > 0

    def __ge__(self, other):
        c = self._compare(other)
        return NotImplemented if c is None else c >= 0

    def __eq__(self, other):
        o = self._other(other)
        return NotImplemented if o is None else (self.c0, self.c1) == o

    def __hash__(self):
        return hash(self.c0) if self.c1 == 0 else hash((self.c0, self.c1))

    def __str__(self):
        if self.c1 == 0:
            return str(self.c0)
        term = "eps" if abs(self.c1) == 1 else f"{abs(self.c1)} eps"
        if self.c0 == 0:
            return term if self.c1 > 0 else f"-{term}"
        return f"{self.c0} {'+' if self.c1 > 0 else '-'} {term}"

    def __repr__(self):
        return f"Affine({self}, eps in ({self.lo}, {self.hi}))"


# ---------------------------------------------------------------------------
# First Fit and Best Fit
# ---------------------------------------------------------------------------

class Packer:
    """Online First Fit ('ff') or Best Fit ('bf') with exact arithmetic.

    Sizes may be ints, Fractions or Affine numbers. Bins are numbered in the
    order they are opened. An item fits in a bin if its size is at most the
    bin's free space (equality allowed).
      First Fit puts the item into the lowest-numbered bin it fits in.
      Best Fit puts it into the bin with the least free space among those it
      fits in, the lowest-numbered one on a tie.
    Both open a new bin when the item fits in no open bin.

    floor: a lower bound on every item that will be added. A bin with less
    free space than that can never take another item, so it is no longer
    searched (it still counts as a bin). None searches every bin.
    """

    def __init__(self, rule, capacity=1, floor=None):
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}; use one of {sorted(RULES)}")
        self.rule, self.capacity, self.floor = rule, capacity, floor
        self.items = []    # names of the items in each bin, in arrival order
        self.free = []     # free space left in each bin
        self.live = []     # numbers of the bins still searched, in bin order
        self.fitting = []  # for each item: in how many bins it fitted on arrival

    @property
    def bins(self):
        return len(self.free)

    def live_state(self):
        """Free space of the bins that can still take an item, in bin order.

        Everything First Fit and Best Fit do from now on depends only on this.
        """
        return tuple(self.free[j] for j in self.live)

    def add(self, size, name="?"):
        """Pack one item; return the (0-based) number of its bin."""
        if not 0 < size <= self.capacity:
            raise ValueError(f"item {name} has size {size}, outside (0, {self.capacity}]")
        if self.floor is not None and size < self.floor:
            raise ValueError(f"item {name} is smaller than floor = {self.floor}")
        fits = [j for j in self.live if size <= self.free[j]]
        self.fitting.append(len(fits))
        if not fits:
            j = self.bins
            self.items.append([])
            self.free.append(self.capacity)
            self.live.append(j)
        elif self.rule == "ff":
            j = fits[0]
        else:
            j = fits[0]
            for k in fits[1:]:
                if self.free[k] < self.free[j]:
                    j = k
        self.items[j].append(name)
        self.free[j] = self.free[j] - size
        if self.floor is not None and self.free[j] < self.floor:
            self.live.remove(j)
        return j


def pack(items, rule, capacity=1):
    """Pack a list of (name, size) pairs with rule 'ff' or 'bf'; return the Packer."""
    floor = min(size for _, size in items) if items else None
    packer = Packer(rule, capacity, floor)
    for name, size in items:
        packer.add(size, name)
    return packer


def to_integers(items):
    """Scale (name, size) pairs by the lcm D of the size denominators.

    Returns (scaled items, D). Packing the scaled items into bins of capacity
    D is the same as packing the originals into bins of capacity 1, and
    integer arithmetic is much faster than Fraction arithmetic.
    """
    D = lcm(*(Fraction(size).denominator for _, size in items))
    return [(name, int(size * D)) for name, size in items], D


def count_bins(items, rule):
    """Run rule on (name, size) pairs, capacity 1, exactly.

    Returns (number of bins, most bins any single item fitted in on arrival).
    """
    for name, size in items:
        if not 0 < size <= 1:
            raise ValueError(f"item {name} has size {size}, outside (0, 1]")
    scaled, D = to_integers(items)
    packer = pack(scaled, rule, capacity=D)
    return packer.bins, max(packer.fitting, default=0)


# ---------------------------------------------------------------------------
# The construction of Section 3.2
# ---------------------------------------------------------------------------

def period(K, eps):
    """One period P as a list of (name, size) pairs, 8K + 2 items.

    eps is a Fraction for a concrete run, or Affine.eps() to keep it symbolic.
    """
    if not isinstance(K, int) or K < 1:
        raise ValueError(f"K must be an integer >= 1, got {K!r}")
    half, quarter = Fraction(1, 2), Fraction(1, 4)
    s = quarter + eps
    a, a_prime = half - 5 * eps, half + 5 * eps
    b, b_prime = half - eps, half + eps
    eta = (Fraction(1, 8) - 5 * eps) / K
    x = {i: quarter + 4 * eps + i * eta for i in range(1, K + 1)}
    y = {i: Fraction(3, 4) - eps - x[i] for i in range(1, K + 1)}

    P = [("a'", a_prime), ("s", s), ("a", a)]
    for i in range(1, K + 1):  # chain up
        P += [(f"x{i}", x[i]), (f"y{i}", y[i])]
    for i in range(K, 0, -1):  # chain down
        P += [(f"y{i}", y[i]), (f"x{i}", x[i])]
    P += [("a", a), ("a'", a_prime), ("s", s)]
    P += [("s", s), ("b", b), ("b'", b_prime), ("s", s)] * (K - 1)
    return P


def sequences(K, T, eps):
    """(tau, tau_prime) with tau = <1/2, P^T> and tau' = P^T."""
    if not isinstance(T, int) or T < 0:
        raise ValueError(f"T must be an integer >= 0, got {T!r}")
    tau_prime = period(K, eps) * T
    half = Fraction(1, 2) + 0 * eps  # the same kind of number as eps
    return [("1/2", half)] + tau_prime, tau_prime


def predicted(K, T):
    """The bin counts proved in lower_bound_proof.md: (A(tau), A(tau'))."""
    return (3 * K + 1) * T + 1, (4 * K + 1) * T


def in_hypothesis(eps):
    return 0 < eps < EPS_LIMIT


# ---------------------------------------------------------------------------
# check: exact simulation for concrete values
# ---------------------------------------------------------------------------

def figure1_check():
    """The report's Figure 1, as a test of the simulator: capacity 9,
    sigma = (1,3,6,6,4,1,3,3). FF and BF use 3 bins, and 4 without item 1."""
    sigma = [(str(v), v) for v in (1, 3, 6, 6, 4, 1, 3, 3)]
    for rule in RULES:
        got = (pack(sigma, rule, 9).bins, pack(sigma[1:], rule, 9).bins)
        if got != (3, 4):
            raise AssertionError(f"{RULES[rule]} gives {got} on Figure 1, expected (3, 4)")


def run_check(Ks, Ts, epsilons, rules, csv_path=None):
    """Simulate every combination and print a table.

    Returns True if every run with 0 < eps < 1/40 matches the formulas.
    """
    figure1_check()
    print("Simulator test, report Figure 1 (capacity 9): FF and BF use 3 bins on "
          "sigma and 4 on sigma', as in the figure.")
    print("Exact simulation, capacity 1. Proved: A(tau) = (3K+1)T + 1, "
          "A(tau') = (4K+1)T.\n")
    tau_prime_label = "A(tau')"
    head = (f"{'K':>4} {'T':>5}  {'eps':<9} {'alg':<4} {'items':>7} {'A(tau)':>7} "
            f"{tau_prime_label:>8}  {'ratio':<8}  {'(4K+1)/(3K+1)':<13}  result")
    print(head)
    print("-" * len(head))

    rows, all_ok, outside, most_fits, in_range_runs = [], True, False, 0, 0
    for eps in epsilons:
        for K in Ks:
            for T in Ts:
                tau, tau_prime = sequences(K, T, eps)
                want_tau, want_prime = predicted(K, T)
                for rule in rules:
                    row = {"K": K, "T": T, "eps": str(eps), "algorithm": rule,
                           "items": len(tau), "predicted_tau": want_tau,
                           "predicted_tau_prime": want_prime,
                           "limit": f"{(4 * K + 1) / (3 * K + 1):.6f}",
                           "eps_in_range": in_hypothesis(eps)}
                    try:
                        got_tau, _ = count_bins(tau, rule)
                        got_prime, fits = count_bins(tau_prime, rule)
                    except ValueError as err:  # sizes outside (0, 1]
                        print(f"{K:>4} {T:>5}  {str(eps):<9} {rule.upper():<4} error: {err}")
                        all_ok = all_ok and not in_hypothesis(eps)
                        continue
                    match = (got_tau, got_prime) == (want_tau, want_prime)
                    if in_hypothesis(eps):
                        all_ok = all_ok and match
                        most_fits = max(most_fits, fits)
                        in_range_runs += 1
                    else:
                        outside = True
                    result = "ok" if match else f"MISMATCH (expected {want_tau}, {want_prime})"
                    if not in_hypothesis(eps):
                        result += "  [eps >= 1/40]"
                    row.update(bins_tau=got_tau, bins_tau_prime=got_prime,
                               ratio=f"{got_prime / got_tau:.6f}", matches=match)
                    rows.append(row)
                    print(f"{K:>4} {T:>5}  {str(eps):<9} {rule.upper():<4} {len(tau):>7} "
                          f"{got_tau:>7} {got_prime:>8}  {row['ratio']:<8}  "
                          f"{row['limit']:<13}  {result}")

    print()
    if outside:
        print("Rows marked [eps >= 1/40] are outside the theorem's hypothesis; "
              "a mismatch there is not an error.")
    if in_range_runs and most_fits <= 1:
        print("In every run with 0 < eps < 1/40, each item of tau' fitted in at most "
              "one open bin when it arrived.")
    elif in_range_runs:
        print(f"Some item of tau' fitted in {most_fits} open bins when it arrived.")
    if not all_ok:
        print("Some runs with 0 < eps < 1/40 do NOT match the formulas.")
    elif in_range_runs:
        print(f"All {in_range_runs} runs with 0 < eps < 1/40 match the formulas.")
    else:
        print("No run had 0 < eps < 1/40, so nothing was checked against the formulas.")

    if csv_path:
        fields = ["K", "T", "eps", "algorithm", "items", "bins_tau", "bins_tau_prime",
                  "ratio", "predicted_tau", "predicted_tau_prime", "limit", "matches",
                  "eps_in_range"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {csv_path}")
    return all_ok


# ---------------------------------------------------------------------------
# prove: symbolic runs, for all eps in an interval and all T
# ---------------------------------------------------------------------------

def prove(K, rule, lo=0, hi=EPS_LIMIT, max_periods=10):
    """Prove the formulas for one K and rule, for all eps in (lo, hi), all T.

    Packs tau and tau' period by period with eps symbolic. Each comparison is
    decided for the whole interval at once (see Affine), so the run is valid
    for every eps in it. After each period the state of the bins that can
    still take items is recorded; once a state repeats, every later period
    repeats the same steps, so checking the counts up to that point proves
    them for every T.

    Returns {'tau': ..., "tau'": ...}, each a dict with the number of periods
    simulated and the most bins any item fitted in. Raises DependsOnEps if a
    decision depends on eps, and AssertionError if a count is wrong.
    """
    eps = Affine.eps(lo, hi)
    P = period(K, eps)
    try:
        floor = min(size for _, size in P)  # s: no item is smaller
    except DependsOnEps as err:
        raise DependsOnEps(f"which item is smallest depends on eps: {err}") from None
    start_tau, _ = sequences(K, 0, eps)  # just the item 1/2
    report = {}
    for which, start, slope, constant in (("tau", start_tau, 3 * K + 1, 1),
                                          ("tau'", [], 4 * K + 1, 0)):
        packer = Packer(rule, capacity=1 + 0 * eps, floor=floor)
        counts, states, t = [], [], 0  # t: number of the period being packed
        while not states or states[-1] not in states[:-1]:
            if t > max_periods:
                raise AssertionError(f"{which}: no repeated state in {max_periods} periods")
            for name, size in (start if t == 0 else P):
                try:
                    packer.add(size, name)
                except DependsOnEps as err:
                    where = "first item" if t == 0 else f"period {t}"
                    raise DependsOnEps(f"{which}, {where}, item {name}: {err}") from None
            counts.append(packer.bins)
            states.append(packer.live_state())
            t += 1
        # The state after period i equals the state after period j = last.
        # From period i on, the run repeats every j - i periods, so the
        # counts for T = 0..j settle every T (see the docstring).
        for T, n in enumerate(counts):
            if n != slope * T + constant:
                raise AssertionError(f"{which}, T = {T}: {n} bins, the formula gives "
                                     f"{slope * T + constant}")
        report[which] = {"periods": len(counts) - 1, "most_fits": max(packer.fitting)}
    return report


def compact(values):
    """[1, 2, 3, 5] -> '1-3, 5'."""
    values, parts, i = sorted(set(values)), [], 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[j] + 1:
            j += 1
        parts.append(str(values[i]) if i == j else f"{values[i]}-{values[j]}")
        i = j + 1
    return ", ".join(parts)


def run_prove(Ks, rules, lo=Fraction(0), hi=EPS_LIMIT):
    """Run prove for every K and rule, print a table. Returns True if all proved."""
    print(f"Symbolic runs: eps is any number in ({lo}, {hi}), T is any integer >= 1.\n")
    names = "  ".join(f"{rule.upper():<6}" for rule in rules)
    tau_prime_label = "A(tau')"
    head = (f"{'K':>4}  {'A(tau)':<12}  {tau_prime_label:<12}  {names}  "
            "most bins an item of tau' fits in")
    print(head)
    print("-" * len(head))
    failures = []
    for K in Ks:
        cells, most, row_ok = [], 0, True
        for rule in rules:
            try:
                report = prove(K, rule, lo, hi)
                cells.append("proved")
                most = max(most, report["tau'"]["most_fits"])
            except (DependsOnEps, AssertionError, ValueError) as err:
                cells.append("FAILED")
                failures.append(f"K = {K}, {RULES[rule]}: {err}")
                row_ok = False
        print(f"{K:>4}  {f'{3 * K + 1}T + 1':<12}  {f'{4 * K + 1}T':<12}  "
              + "  ".join(f"{c:<6}" for c in cells) + f"  {most if row_ok else '-'}")
    print()
    if failures:
        print("Not proved:")
        for line in failures:
            print("  " + line)
        return False
    algs = " and ".join(RULES[rule] for rule in rules)
    verb = "use" if len(rules) > 1 else "uses"
    print(f"Proved for K = {compact(Ks)}: for every eps in ({lo}, {hi}) and every T >= 1, "
          f"{algs} {verb} (3K+1)T + 1 bins on tau and (4K+1)T bins on tau'.")
    return True


# ---------------------------------------------------------------------------
# trace: the bins, with item names
# ---------------------------------------------------------------------------

def run_trace(K, T, eps, rule):
    """Print the bins rule builds on tau and tau' (eps None: symbolic)."""
    symbolic = eps is None
    if symbolic:
        eps = Affine.eps()
    P = period(K, eps)
    floor = min(size for _, size in P)
    tau, tau_prime = sequences(K, T, eps)
    where = "eps symbolic, any value in (0, 1/40)" if symbolic else f"eps = {eps}"
    want = predicted(K, T)
    for which, items, offset, expected in (("tau", tau, 1, want[0]),
                                           ("tau'", tau_prime, 0, want[1])):
        packer = Packer(rule, capacity=1 + 0 * eps, floor=floor)
        opened = []
        for k, (name, size) in enumerate(items):
            before = packer.bins
            packer.add(size, name)
            if packer.bins > before:
                opened.append("start" if k < offset else f"period {(k - offset) // len(P) + 1}")
        contents = [", ".join(names) for names in packer.items]
        width = max(len("items"), *map(len, contents))
        print(f"\n{RULES[rule]} on {which} (K = {K}, T = {T}, {where}): "
              f"{packer.bins} bins (formula: {expected})")
        print(f"{'bin':>4}  {'opened in':<10}  {'items':<{width}}  free space")
        for j in range(packer.bins):
            print(f"{j + 1:>4}  {opened[j]:<10}  {contents[j]:<{width}}  {packer.free[j]}")


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def parse_ints(text):
    """'1-5,10' -> [1, 2, 3, 4, 5, 10]; every value must be >= 1."""
    values = []
    try:
        for part in text.split(","):
            if "-" in part:
                first, last = part.split("-", 1)
                values.extend(range(int(first), int(last) + 1))
            else:
                values.append(int(part))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected integers like 3, 1-10 or 1,2,5; got {text!r}")
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError(f"values must be integers >= 1, got {text!r}")
    return values


def parse_fraction(text):
    """'1/100', '0.01' or '1e-2' -> Fraction(1, 100)."""
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError(f"expected a number like 1/100 or 0.01, got {text!r}")


def parse_eps(text):
    value = parse_fraction(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"eps must be positive, got {text!r}")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    check = sub.add_parser("check", help="exact simulation for concrete K, T and eps")
    check.add_argument("-K", type=parse_ints, default=[1, 2, 3, 10],
                       help="chain lengths, e.g. 3, 1-10 or 1,2,5 (default 1,2,3,10)")
    check.add_argument("-T", type=parse_ints, default=[1, 10, 100],
                       help="numbers of periods (default 1,10,100)")
    check.add_argument("--eps", type=parse_eps, nargs="+", default=[Fraction(1, 100)],
                       help="values of eps, e.g. 1/100 0.001 (default 1/100)")
    check.add_argument("--alg", choices=RULES, nargs="+", default=list(RULES),
                       help="algorithms (default: ff bf)")
    check.add_argument("--csv", metavar="FILE", help="also write the results to FILE")

    prove_cmd = sub.add_parser("prove", help="symbolic proof for every eps and T, per K")
    prove_cmd.add_argument("-K", type=parse_ints, default=list(range(1, 11)),
                           help="chain lengths, e.g. 1-30 (default 1-10)")
    prove_cmd.add_argument("--interval", nargs=2, type=parse_fraction, metavar=("LO", "HI"),
                           default=[Fraction(0), EPS_LIMIT],
                           help="the open interval eps ranges over (default 0 1/40)")
    prove_cmd.add_argument("--alg", choices=RULES, nargs="+", default=list(RULES),
                           help="algorithms (default: ff bf)")

    trace = sub.add_parser("trace", help="print the bins of tau and tau'")
    trace.add_argument("-K", type=int, default=2, help="chain length (default 2)")
    trace.add_argument("-T", type=int, default=1, help="number of periods (default 1)")
    trace.add_argument("--eps", type=parse_eps, default=None,
                       help="a value of eps (default: keep eps symbolic)")
    trace.add_argument("--alg", choices=RULES, default="bf", help="algorithm (default bf)")

    args = parser.parse_args(argv)
    if args.command == "check":
        ok = run_check(args.K, args.T, args.eps, args.alg, args.csv)
    elif args.command == "prove":
        lo, hi = args.interval
        if not lo < hi:
            prove_cmd.error("--interval needs LO < HI")
        ok = run_prove(args.K, args.alg, lo, hi)
    elif args.command == "trace":
        if args.K < 1 or args.T < 1:
            trace.error("-K and -T must be at least 1")
        run_trace(args.K, args.T, args.eps, args.alg)
        ok = True
    else:
        ok = run_check([1, 2, 3, 10], [1, 10, 100], [Fraction(1, 100)], list(RULES))
        print("\n")
        ok = run_prove(list(range(1, 11)), list(RULES)) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
