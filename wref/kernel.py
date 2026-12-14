"""Exact *local* weighted edit medoid, not a whole-walk median solver.

Requires numpy and edlib. Input alleles must be literal, oriented sequences
(including b'' for deletion); resolve symbolic alleles and nested paths upstream.
No per-process pool or I/O: parallelize chunks of bubbles in the caller.
"""
from math import fsum

import edlib
import numpy as np


def _distance(a, b):
    if a == b:
        return 0
    if not a or not b or max(len(a), len(b)) == 1:
        return max(len(a), len(b))
    d = edlib.align(a, b, mode='NW', task='distance')['editDistance']
    if d < 0:
        raise RuntimeError('edlib failed to return a global distance')
    return d


def _exact_masses(w, h, n):
    # Binary64 weights are dyadic. Integer costs avoid *both* fragile pruning
    # and tolerance-dependent winners. Ignore missing before picking the scale.
    terms = [(a, x.as_integer_ratio()) for a, x in zip(h.tolist(), w.tolist()) if a >= 0]
    scale = max(t[1] for _, t in terms)
    mass = [0] * n
    for a, (num, den) in terms:
        mass[a] += num * (scale // den)
    return mass, scale


def _solve(seq, idx, mass):
    """Distinct carried strings, representative input indices and integer masses."""
    n = len(seq)
    total = sum(mass)
    if not total:
        return min(idx), 0
    pivot = max(range(n), key=mass.__getitem__)
    # Strict majority wins uniquely by triangle inequality. At exactly half,
    # a lower-index, even zero-mass, string can also minimize the objective.
    major = 2 * mass[pivot] > total
    if n == 2 or major:
        if n == 2 and not major:
            pivot = 0 if idx[0] < idx[1] else 1
        return idx[pivot], sum(m * _distance(seq[pivot], s)
                               for s, m in zip(seq, mass) if m)

    # Compute the length-only lower bound for every candidate with one sweep.
    lens = list(map(len, seq))
    lower = [0] * n
    bound = sum(m * x for x, m in zip(lens, mass))
    left = prev = 0
    for i in sorted(range(n), key=lens.__getitem__):
        bound += (2 * left - total) * (lens[i] - prev)
        lower[i] = bound
        left += mass[i]
        prev = lens[i]
    pivot = min(range(n), key=lambda i: (lower[i], -mass[i], idx[i]))
    dp = [_distance(seq[pivot], s) for s in seq]
    best = (sum(d * m for d, m in zip(dp, mass)), idx[pivot])
    order = sorted((j for j in range(n) if mass[j]), key=mass.__getitem__, reverse=True)
    # Reuse symmetric distances. Abandon losing rows as soon as the partial
    # sum plus the remaining lower bound cannot improve the incumbent tuple.
    cache = [dict() for _ in range(n)]
    for i in sorted(range(n), key=lambda k: (lower[k], idx[k])):
        if (lower[i], idx[i]) >= best:
            break
        if i == pivot:
            continue
        # Each unknown distance exceeds or equals both its length bound
        # and |d(i,pivot)-d(j,pivot)|, by the reverse triangle inequality.
        score = lower[i]
        for j in order:
            if i != j:
                score += mass[j] * max(0, abs(dp[i] - dp[j]) - abs(lens[i] - lens[j]))
        if (score, idx[i]) >= best:
            continue
        for j in order:
            if i == j or j == pivot:
                continue  # pivot bound is exact on both entries
            d = cache[i].get(j)
            if d is None:
                d = _distance(seq[i], seq[j])
                cache[j][i] = d
            score += mass[j] * (d - max(abs(dp[i] - dp[j]), abs(lens[i] - lens[j])))
            if (score, idx[i]) >= best:
                break
        else:
            best = score, idx[i]
    return best[1], best[0]


def solve_bubble(alleles: list[bytes], w: np.ndarray, hap_allele: np.ndarray) -> tuple[int, float]:
    """Return (smallest optimal carried index, unnormalized weighted edit cost).

    Supply training haplotypes ONLY. -1 is missing, not reference. Missing
    carriers contribute neither votes nor candidates. A called haplotype of
    weight zero still supplies a candidate. No calls returns (-1, 0.0).
    Select on binary64 inputs, not user-rounded scores. Returned costs are
    floating point (roundoff possible); use probability-scale weights.
    """
    h = np.asarray(hap_allele)
    w = np.asarray(w, dtype=np.float64)
    if h.ndim != 1 or h.shape != w.shape or h.dtype.kind != 'i':
        raise ValueError('expected aligned vectors and signed allele indices')
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('weights must be finite and nonnegative')
    if not h.size:
        return -1, 0.0
    lo, hi = int(h.min()), int(h.max())
    if lo < -1 or hi >= len(alleles):
        raise ValueError('invalid allele index')
    if hi == -1:
        return -1, 0.0
    if any(not isinstance(s, bytes) or len(s) >= 2**31 for s in alleles):
        raise ValueError('expected literal byte strings of length < 2**31')
    if lo == hi:
        return hi, 0.0
    if lo == 0 and hi == 1:
        if alleles[0] == alleles[1]:
            return 0, 0.0
        # Correctly rounded sums can tie for unequal exact masses, but a
        # strict separation is safe. Recheck close calls in integer arithmetic.
        a = fsum(w[h == 0].tolist())
        b = fsum(w[h == 1].tolist())
        if abs(a - b) > max(a, b) * 1e-14:
            return int(b > a), min(a, b) * _distance(alleles[0], alleles[1])
    # A strict majority for one *index* also implies one for its spelling.
    # Sum both sides with fsum; the separation guard only selects a fast
    # path. All close comparisons go through exact integer arithmetic.
    if lo >= 0 and hi > 1:
        sums = np.bincount(h, weights=w)
        i = int(sums.argmax())
        if sums[i] > 0.5 * sums.sum():
            same = h == i
            a = fsum(w[same].tolist())
            b = fsum(w[~same].tolist())
            if a - b > a * 1e-14:
                if alleles.count(alleles[i]) > 1:
                    i = min(j for j in np.flatnonzero(np.bincount(h)).tolist()
                            if alleles[j] == alleles[i])
                cost = fsum(float(sums[j]) * _distance(alleles[i], alleles[j])
                            for j in np.flatnonzero(sums).tolist() if j != i)
                return i, cost
    counts = np.bincount(h if lo >= 0 else h[h >= 0], minlength=len(alleles))
    masses, scale = _exact_masses(w, h, len(alleles))
    by_string = {}
    for i in np.flatnonzero(counts).tolist():
        k = by_string.setdefault(alleles[i], i)
        if i != k:
            masses[k] += masses[i]
    if len(by_string) == 1:
        return next(iter(by_string.values())), 0.0
    idx = list(by_string.values())
    winner, cost = _solve(list(by_string), idx, [masses[i] for i in idx])
    return winner, cost / scale


# ---- WREF pipeline helper (not part of Vesper's kernel): exact all-pairs ED matrix used by extract3 ----
def cost_matrix(alleles):
    """Exact pairwise ED over alleles; identical strings collapsed (computed once)."""
    uniq = {}
    idx = [uniq.setdefault(a, len(uniq)) for a in alleles]
    U = list(uniq)
    m = np.zeros((len(U), len(U)), dtype=np.int64)
    for i in range(len(U)):
        for j in range(i + 1, len(U)):
            m[i, j] = m[j, i] = _distance(U[i], U[j])
    idx = np.array(idx)
    return m[np.ix_(idx, idx)]
