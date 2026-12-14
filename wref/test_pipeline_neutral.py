"""Pipeline (wrefgw2.Chrom.median, vectorized + exact near-tie resolution, alias collapse) must pick the same SPELLING
as Vesper's solve_neutral on Vesper's randomized cases and permutations. Run: WREF_PYLIB=... python -m unittest."""
import random, unittest, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wrefgw2
from vesper_neutral import solve_neutral
from kernel import cost_matrix


def pipeline_pick(alleles, w, h):
    A = len(alleles); C = cost_matrix(alleles)
    d = {'chrom': np.array('t'), 'gt': np.array([h], dtype=np.int16), 'nall': np.array([A], dtype=np.int16),
         'coff': np.array([0, A * A]), 'cost': C.ravel().astype(np.int64), 'pos': np.array([1]), 'rlen': np.array([len(alleles[0])]),
         'alen': np.array([len(a) for a in alleles]), 'aseq': np.frombuffer(b''.join(alleles) + b'\0', dtype=np.uint8)[:sum(map(len, alleles))],
         'aoff': np.concatenate([[0], np.cumsum([len(a) for a in alleles])])}
    C_ = wrefgw2.Chrom(d, np.arange(len(h)))
    b, _, _ = C_.median(np.asarray(w, dtype=np.float64))
    return None if b[0] < 0 else alleles[b[0]]


class T(unittest.TestCase):
    def one(self, a, w, h):
        i, _ = solve_neutral(a, w, np.asarray(h, dtype=np.int32))
        ref = None if i == -1 else a[i]
        self.assertEqual(pipeline_pick(a, w, h), ref, (a, w, h))
        return ref

    def test_edges(self):
        self.one([b"A", b"T", b"T"], [2, 1, 1, 100], [0, 1, 2, -1])
        self.one([b"T", b"A"], [1, 1], [0, 1])
        self.one([b"T", b""], [0, 0], [0, 1])
        self.one([b"AT", b"ATT", b"ACT", b"GAT"], [0, 1, 1, 1], [0, 1, 2, 3])
        self.one([b"ATC", b"GTC", b"AGC", b"ATG"], [0, 1, 1, 1], [0, 1, 2, 3])
        self.one([b"T"], [1], [-1])

    def test_permutations(self):
        r = random.Random(4401)
        for _ in range(1000):
            a = [bytes(r.choices(b"ACGT", k=r.randrange(6))) for _ in range(r.randrange(1, 8))]
            a.append(r.choice(a)); h = r.choices(range(-1, len(a)), k=r.randrange(1, 16))
            w = r.choices([0, 0, 1, 1, 2, 2 ** -80, r.random()], k=len(h))
            s = self.one(a, w, h)
            p = list(range(len(a))); r.shuffle(p)
            hp = [-1 if i == -1 else p.index(i) for i in h]
            self.assertEqual(s, self.one([a[i] for i in p], w[::-1], hp[::-1]))
