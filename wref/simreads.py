#!/usr/bin/env python3
"""Simulate paired reads from one haplotype fasta (chr20/chr22), truth lifted to GRCh38 via its consensus chain.
usage: simreads.py HAP_FASTA HAP_CHAIN HAPNAME SEED OUT_PREFIX  (appends to OUT_PREFIX.R1.fq / .R2.fq)
150 bp pairs, insert N(400,50) >= 200, 0.1% substitutions, 5x per chromosome. Read name:
  HAPNAME:chrom:t1:t2  (t1/t2 = 1-based GRCh38 leftmost position of read1/read2)."""
import sys
import numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from chainlift import Lift

fa, chain, hname, seed, pre = sys.argv[1:6]
L = Lift(chain); rng = np.random.default_rng(int(seed))
RL, COVX, ERR = 150, 5, 0.001
comp = bytes.maketrans(b'ACGTN', b'TGCAN')
seqs = {}; name = None; buf = []
for line in open(fa):
    if line.startswith('>'):
        if name:
            seqs[name] = ''.join(buf).upper()
        name = line[1:].split()[0]; buf = []
    else:
        buf.append(line.strip())
if name:
    seqs[name] = ''.join(buf).upper()
o1 = open(pre + '.R1.fq', 'a'); o2 = open(pre + '.R2.fq', 'a')
n_tot = 0
for chrom, s in seqs.items():
    arr = np.frombuffer(s.encode(), dtype=np.uint8)
    n = int(len(s) * COVX / (2 * RL))
    ins = np.maximum(rng.normal(400, 50, n).astype(np.int64), 200)
    st = rng.integers(0, len(s) - 1000, n)
    en = st + ins
    t1 = L.lift(chrom, st) + 1; t2 = L.lift(chrom, en - RL) + 1
    isN = np.cumsum(arr == ord('N')); isN = np.concatenate([[0], isN])
    keep = (isN[en] - isN[st]) == 0
    bases = np.frombuffer(b'ACGT', dtype=np.uint8)
    q = 'I' * RL
    for k in np.where(keep)[0]:
        r1 = arr[st[k]:st[k] + RL].copy(); r2 = arr[en[k] - RL:en[k]].copy()
        for r in (r1, r2):
            e = rng.random(RL) < ERR
            if e.any():
                r[e] = bases[rng.integers(0, 4, e.sum())]
        r2s = r2.tobytes().translate(comp)[::-1].decode()
        nm = f'{hname}:{chrom}:{t1[k]}:{t2[k]}'
        o1.write(f'@{nm}/1\n{r1.tobytes().decode()}\n+\n{q}\n'); o2.write(f'@{nm}/2\n{r2s}\n+\n{q}\n')
    n_tot += int(keep.sum())
print('SIMREADS_OK', hname, n_tot)
