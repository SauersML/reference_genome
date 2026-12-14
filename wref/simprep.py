#!/usr/bin/env python3
"""AMENDMENT_2 simulated-truth donors: per superpop, first held-out sample (hold-out hash order) with both haps >= 99%
called on every given chromosome. Writes OUTDIR/sim/haps_<chr>.npz (allele vectors per hap, missing -> REF) + sim_samples.tsv.
usage: simprep.py OUTDIR CHR.npz [...]"""
import sys, os, hashlib
import numpy as np

out = sys.argv[1]; npzs = sys.argv[2:]
os.makedirs(f'{out}/sim', exist_ok=True)
rows = [l.split('\t') for l in open(f'{out}/holdout.tsv').read().splitlines()[1:]]
D = [np.load(f) for f in npzs]
hap = list(D[0]['hap_names'])
def cov_ok(s):
    for d in D:
        for k in ('#1', '#2'):
            if (d['gt'][:, hap.index(s + k)] >= 0).mean() < 0.99:
                return False
    return True
pick = []
for sp in ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']:
    cands = sorted([r[0] for r in rows if r[2] == sp and r[3] == '1'],
                   key=lambda s: hashlib.sha256(('wref-holdout-v1:' + s).encode()).hexdigest())
    ok = [s for s in cands if cov_ok(s)]
    if ok:
        pick.append((sp, ok[0]))
    print(sp, 'held-out', len(cands), 'covered', len(ok), 'pick', ok[0] if ok else None)
with open(f'{out}/sim/sim_samples.tsv', 'w') as f:
    for sp, s in pick:
        f.write(f'{sp}\t{s}\n')
for d in D:
    chrom = str(d['chrom']); B = {'pos': d['pos']}
    for sp, s in pick:
        for k in ('#1', '#2'):
            g = d['gt'][:, hap.index(s + k)].astype(np.int64)
            B[(s + k).replace('#', '_')] = np.where(g < 0, 0, g)
    np.savez(f'{out}/sim/haps_{chrom}.npz', **B)
print('SIMPREP_OK', len(pick))
