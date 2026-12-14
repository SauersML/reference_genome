"""Order-sensitive allele keys for panel blocks (Vesper bgajcexr): polynomial rolling hash over the ORDERED oriented-node
sequence, mod 2^64 with odd bases (invertible), so a slice key does not depend on its offset in the walk.
key(s, e) = (H[e] - H[s]) * Binv^s, H[i] = sum_{j<i} R[node_j, orient_j] * B^j."""
import numpy as np

M64 = np.uint64


def prefix(nodes, orient, R, B):
    """nodes, orient: int arrays (one walk); R: uint64 (N, 2) random table; B: odd uint64 base."""
    n = len(nodes)
    with np.errstate(over='ignore'):
        pw = np.ones(n, dtype=np.uint64)
        if n > 1:
            pw[1:] = np.cumprod(np.full(n - 1, B, dtype=np.uint64), dtype=np.uint64)
        terms = R[nodes, orient].astype(np.uint64) * pw
        H = np.concatenate([np.zeros(1, np.uint64), np.cumsum(terms, dtype=np.uint64)])
        Binv = np.uint64(pow(int(B), -1, 2 ** 64))
        pinv = np.ones(n + 1, dtype=np.uint64)
        if n > 0:
            pinv[1:] = np.cumprod(np.full(n, Binv, dtype=np.uint64), dtype=np.uint64)
    return H, pinv


def slice_keys(H, pinv, s, e):
    with np.errstate(over='ignore'):
        return (H[e] - H[s]) * pinv[s]
