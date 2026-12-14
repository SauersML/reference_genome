"""WREF all-pairs reference kernel (cross-check for Vesper's kernel.solve_bubble). AMENDMENT_4 contract. Swappable: any function with this signature can replace solve_bubble.

solve_bubble(alleles: list[bytes], w: float64[n_hap], hap_allele: int32[n_hap]) -> (best_index, weighted_cost)
  hap_allele -1 = missing. Candidates = carried alleles (zero-weight carriers included). Ties -> smallest index.
  weighted_cost = sum_j w_j * ED(alleles[best], alleles[hap_allele[j]]) over callable j (unnormalized).
  All missing -> (-1, 0.0).
"""
import os, sys
_pl = os.environ.get('WREF_PYLIB')
if _pl and _pl not in sys.path:
    sys.path.insert(0, _pl)
import numpy as np
import edlib


def ed(a: bytes, b: bytes) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    return edlib.align(a, b, mode='NW', task='distance')['editDistance']


def cost_matrix(alleles):
    """Exact pairwise ED over alleles; identical strings collapsed (computed once)."""
    uniq = {}
    idx = [uniq.setdefault(a, len(uniq)) for a in alleles]
    U = list(uniq)
    m = np.zeros((len(U), len(U)), dtype=np.int64)
    for i in range(len(U)):
        for j in range(i + 1, len(U)):
            m[i, j] = m[j, i] = ed(U[i], U[j])
    idx = np.array(idx)
    return m[np.ix_(idx, idx)]


def solve_bubble(alleles, w, hap_allele):
    hap_allele = np.asarray(hap_allele); w = np.asarray(w, dtype=np.float64)
    ok = hap_allele >= 0
    if not ok.any():
        return -1, 0.0
    A = len(alleles)
    W = np.bincount(hap_allele[ok], weights=w[ok], minlength=A)
    carried = np.zeros(A, bool); carried[np.unique(hap_allele[ok])] = True
    tot = W.sum()
    # exact majority certificate (ED is a metric)
    a = int(np.argmax(W))
    if tot > 0 and W[a] > tot / 2:
        others = np.flatnonzero((W > 0) & (np.arange(A) != a))
        return a, float(sum(W[b] * ed(alleles[a], alleles[b]) for b in others))
    C = cost_matrix(alleles)
    V = W @ C
    V[~carried] = np.inf
    best = int(np.argmin(V))          # first minimum = smallest index
    return best, float(V[best])
