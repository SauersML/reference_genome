"""WREF kernel module. solve_bubble = Vesper's exact kernel (vesper_kernel.py, verbatim from vesper/kernel d8842c6).
cost_matrix = WREF loader helper used by extract3 (exact all-pairs edit distances for the per-bubble tables that the
controls and held-out scoring need). Swap the kernel by changing the import below."""
import os, sys
_pl = os.environ.get('WREF_PYLIB')
if _pl and _pl not in sys.path:
    sys.path.insert(0, _pl)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import edlib
from vesper_kernel import solve_bubble  # noqa: F401  (the per-bubble kernel)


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
