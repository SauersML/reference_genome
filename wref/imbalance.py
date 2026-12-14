#!/usr/bin/env python3
"""AMENDMENT_3 panel-imbalance test. usage: imbalance.py OUTDIR CHR.npz [...]
Needs OUTDIR/{K.npy, weights.tsv, holdout.tsv} from wref2.py (K rows in weights.tsv order). Writes imbalance.json/.tsv."""
import sys, os, json, hashlib, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from wref2 import Chrom, solve_w

out = sys.argv[1]; npzs = sys.argv[2:]
K = np.load(f'{out}/K.npy')
L = open(f'{out}/weights.tsv').read().splitlines()[1:]
hn = [l.split('\t')[0] for l in L]; sp = np.array([l.split('\t')[2] for l in L])
samp = np.array([h.split('#')[0] for h in hn])
ho = {l.split('\t')[0]: l.split('\t')[2] for l in open(f'{out}/holdout.tsv').read().splitlines()[1:] if l.split('\t')[3] == '1'}
scen = {'FULL': np.ones(len(hn), bool)}
for g in ('AFR', 'EUR'):
    ss = sorted(set(samp[sp == g]), key=lambda s: hashlib.sha256(('wref-imbalance-v1:' + s).encode()).hexdigest())
    drop = set(ss[:len(ss) // 2])
    scen[f'{g}-half'] = ~np.isin(samp, list(drop))
W = {}; info = {}
for nm, keep in scen.items():
    idx = np.where(keep)[0]
    w, gap, it = solve_w(K[np.ix_(idx, idx)], 0.0)
    wf = np.zeros(len(hn)); wf[idx] = w
    eq = np.zeros(len(hn)); eq[idx] = 1 / len(idx)
    W[nm] = {'w': wf, 'eq': eq}
    don = collections.defaultdict(float)
    for i in idx:
        don[samp[i]] += wf[i]
    info[nm] = {'n_haps': int(len(idx)), 'kkt_gap': gap, 'iters': it, 'Neff': float(1 / np.sum(w ** 2)),
                'max_hap_weight': float(w.max()), 'max_hap': hn[idx[int(np.argmax(w))]],
                'max_donor_weight': float(max(don.values())), 'max_donor': max(don, key=don.get),
                'weight_by_superpop': {g: float(wf[sp == g].sum()) for g in sorted(set(sp))},
                'haps_by_superpop': {g: int((keep & (sp == g)).sum()) for g in sorted(set(sp))}}
E = collections.defaultdict(lambda: collections.defaultdict(float))   # (scen, kind) -> hap -> edits
rows = []
for f in npzs:
    d = dict(np.load(f)); hap = list(d['hap_names'])
    hi = np.array([hap.index(h) for h in hn])
    for nm in scen:
        for kind in ('w', 'eq'):
            keep = scen[nm]
            C = Chrom(d, hi[keep])        # candidate traversals from the sub-panel only
            b, _, _ = C.median(W[nm][kind][keep])
            for i, h in enumerate(hap):
                s = h.split('#')[0]
                if s in ho:
                    e, _ = C.edits(C.gt[:, i], b)
                    E[(nm, kind)][h] += e
        print('done', f, flush=True)
res = {'weights': info, 'edits': {}}
for (nm, kind), hv in E.items():
    by = collections.defaultdict(list)
    for h, e in hv.items():
        by[ho[h.split('#')[0]]].append(e)
    res['edits'].setdefault(nm, {})[kind] = {g: float(np.mean(v)) for g, v in sorted(by.items())}
res['shift_vs_FULL'] = {nm: {kind: {g: res['edits'][nm][kind][g] - res['edits']['FULL'][kind][g] for g in res['edits'][nm][kind]}
                             for kind in ('w', 'eq')} for nm in scen if nm != 'FULL'}
json.dump(res, open(f'{out}/imbalance.json', 'w'), indent=1)
print(json.dumps(res['shift_vs_FULL'], indent=1))
print('IMBALANCE_DONE')
