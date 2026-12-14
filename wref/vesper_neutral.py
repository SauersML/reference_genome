"""Local medoid only. Require oriented, consistently framed literal byte strings."""
from collections import Counter
import numpy as np
from kernel import solve_bubble as _solve


def solve_neutral(alleles, w, hap_allele):
    """A carried source index and cost, or (-1, 0.0) for no calls.

    Compare spellings, not returned alias indices, across permutations.
    Zero-weight calls supply candidates and count in the secondary criterion.
    """
    h = np.asarray(hap_allele)
    if h.ndim != 1 or h.dtype.kind != "i" or np.any(h < -1) or np.any(h >= len(alleles)):
        raise ValueError("expected signed indices, -1 for missing")
    if any(not isinstance(s, bytes) or len(s) >= 2**31 for s in alleles):
        raise ValueError("expected literal byte strings of length < 2**31")
    counts = Counter()
    first = {}
    for i, n in enumerate(np.bincount(h[h >= 0])):
        if n:
            counts[alleles[i]] += int(n)
            first.setdefault(alleles[i], i)
    seq = sorted(counts, key=lambda s: (-counts[s], s))
    rank = {s: i for i, s in enumerate(seq)}
    # Final slot maps -1 to -1. Keep every binary64 weight intact.
    lut = np.array([rank.get(s, -1) for s in alleles] + [-1], dtype=np.int64)
    j, cost = _solve(seq, w, lut[h])
    return (-1 if j == -1 else first[seq[j]]), cost
