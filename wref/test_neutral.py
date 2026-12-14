from collections import Counter
from fractions import Fraction
import math, random, unittest
import numpy as np
from vesper_neutral import solve_neutral
from test_kernel import dp


class TestNeutral(unittest.TestCase):
    def check(self,a,w,h):
        i,c = solve_neutral(a,w,np.asarray(h,dtype=np.int32))
        calls = [(a[k],Fraction(float(m))) for k,m in zip(h,w) if k>=0]
        if not calls:
            self.assertEqual((i,c),(-1,0.0)); return None
        cnt = Counter(x for x,_ in calls)
        cost,_,s = min((sum(m*dp(x,y) for y,m in calls),-cnt[x],x) for x in cnt)
        self.assertEqual(i,min(k for k in h if k>=0 and a[k]==s))
        self.assertTrue(math.isclose(c,float(cost),rel_tol=2e-14))
        return a[i]

    def test_edges(self):
        self.check([],[],[]); self.check([b"T"],[1],[-1])
        self.assertEqual(self.check([b"A",b"T",b"T"],[2,1,1,100],[0,1,2,-1]),b"T")
        self.assertEqual(self.check([b"T",b"A"],[1,1],[0,1]),b"A")
        self.assertEqual(self.check([b"T",b""],[0,0],[0,1]),b"")
        self.assertEqual(self.check([b"A",b"T"],[1,1,2**-80,0],[0,1,1,0]),b"T")
        self.assertEqual(self.check([b"AT",b"ATT",b"ACT",b"GAT"],[0,1,1,1],[0,1,2,3]),b"ACT")
        self.assertEqual(self.check([b"ATC",b"GTC",b"AGC",b"ATG"],[0,1,1,1],[0,1,2,3]),b"ATC")

    def test_permutations(self):
        r=random.Random(4401)
        for _ in range(1000):
            a=[bytes(r.choices(b"ACGT",k=r.randrange(6))) for _ in range(r.randrange(1,8))]
            a.append(r.choice(a)); h=r.choices(range(-1,len(a)),k=r.randrange(1,16))
            w=r.choices([0,0,1,1,2,2**-80,r.random()],k=len(h))
            s=self.check(a,w,h)
            p=list(range(len(a))); r.shuffle(p)
            hp=[-1 if i==-1 else p.index(i) for i in h]
            self.assertEqual(s,self.check([a[i] for i in p],w[::-1],hp[::-1]))

    def test_invalid(self):
        for w,h in [([1],[-2]),([1],[1]),([1],[0.]),([float("nan")],[-1]),([1,2],[0])]:
            with self.assertRaises(ValueError): solve_neutral([b"T"],w,h)
