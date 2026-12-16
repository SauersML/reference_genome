"""WREF all-pairs reference kernel (cross-check for vesper_kernel.solve_bubble).

solve_bubble(alleles: list[bytes], w: float64[n_hap], hap_allele: int32[n_hap]) -> (best_index, weighted_cost)
  hap_allele -1 = missing. Candidates = carried alleles (zero-weight carriers included). Ties -> smallest index.
  weighted_cost = sum_j w_j * ED(alleles[best], alleles[hap_allele[j]]) over callable j (unnormalized).
  All missing -> (-1, 0.0).
"""
import numpy as np
from kernel import cost_matrix, ed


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
