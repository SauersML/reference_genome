#!/usr/bin/env python3
"""Pilot readout: diff of each build vs GRCh38/CHM13 (events = differing bubbles, bp = sum allele cost), held-out edits
by superpop (superpop-equal headline, worst superpop). usage: readout.py OUTDIR CHR.npz [...] -> OUTDIR/readout.json"""
import sys, json, csv, collections
import numpy as np

out = sys.argv[1]; npzs = sys.argv[2:]
res = {'diff': {}, 'edits': {}}
for f in npzs:
    d = np.load(f); chrom = str(d['chrom'])
    nall = d['nall'].astype(np.int64); coff = d['coff']; cost = d['cost']
    B = dict(np.load(f'{out}/builds_{chrom}.npz'))
    for ref in ('GRCh38', 'CHM13'):
        r = B[ref]
        for bn, b in B.items():
            if bn == 'pos' or bn == ref:
                continue
            dif = b != r
            bp = int(cost[coff[:-1][dif] + r[dif] * nall[dif] + b[dif]].sum())
            res['diff'].setdefault(chrom, {}).setdefault(ref, {})[bn] = {'events': int(dif.sum()), 'bp': bp}
tot = collections.defaultdict(lambda: collections.defaultdict(float))   # (build) -> hap -> edits summed over chroms
sp = {}
import os
for fn in ('edits.tsv', 'edits_M.tsv'):
    if not os.path.exists(f'{out}/{fn}'):
        continue
    for r in csv.DictReader(open(f'{out}/{fn}'), delimiter='\t'):
        tot[r['build']][r['hap']] += int(r['edits']); sp[r['hap']] = r['superpop']
for bn, hv in tot.items():
    by = collections.defaultdict(list)
    for h, e in hv.items():
        by[sp[h]].append(e)
    means = {s: float(np.mean(v)) for s, v in sorted(by.items())}
    res['edits'][bn] = {'superpop_equal_mean': float(np.mean(list(means.values()))), 'overall_mean': float(np.mean(list(hv.values()))),
                        'by_superpop': means, 'worst_superpop': max(means, key=means.get), 'worst_mean': max(means.values()),
                        'n_haps': len(hv)}
g = res['edits'].get('GRCh38', {}).get('superpop_equal_mean')
for bn, v in res['edits'].items():
    v['vs_GRCh38_frac'] = v['superpop_equal_mean'] / g - 1 if g else None
# headline contrast (lead 03:06Z): R (recombinant median) vs B1w (best single haplotype, same weights).
# One fixed hold-out split, so the CI is a stratified bootstrap over held-out SAMPLES (both haps together), 10000 reps.
rng = np.random.default_rng(20261214)
def spe_mean(bn, samp_list):
    by = collections.defaultdict(list)
    for s_ in samp_list:
        for h in samp_haps[s_]:
            by[sp[h]].append(tot[bn][h])
    return np.mean([np.mean(v) for v in by.values()])
samp_haps = collections.defaultdict(list)
for h in sp:
    samp_haps[h.split('#')[0]].append(h)
strata = collections.defaultdict(list)
for s_, hs in samp_haps.items():
    strata[sp[hs[0]]].append(s_)
for a, b in [('R', 'B1w'), ('Mmap', 'B1w'), ('R', 'Mmap'), ('R', 'GRCh38'), ('R', 'CHM13'), ('B1w', 'GRCh38'), ('R', 'B0w'), ('BMu', 'B1u')]:
    if a not in tot or b not in tot:
        continue
    allS = [s_ for v in strata.values() for s_ in v]
    pt = spe_mean(a, allS) - spe_mean(b, allS)
    bs = []
    for _ in range(10000):
        pick = [s_ for v in strata.values() for s_ in rng.choice(v, len(v), replace=True)]
        bs.append(spe_mean(a, pick) - spe_mean(b, pick))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    res.setdefault('contrasts', {})[f'{a}-{b}'] = {'diff_superpop_equal_mean': float(pt), 'ci95': [float(lo), float(hi)],
        'rel': float(pt / spe_mean(b, allS)), 'per_hap_frac_a_better': float(np.mean([tot[a][h] < tot[b][h] for h in sp]))}
    print(f'{a}-{b}: {pt:.0f} edits/hap [{lo:.0f}, {hi:.0f}] rel {pt / spe_mean(b, allS) * 100:+.2f}%')
json.dump(res, open(f'{out}/readout.json', 'w'), indent=1)
for bn, v in sorted(res['edits'].items(), key=lambda x: x[1]['superpop_equal_mean']):
    print(f"{bn:10s} spEq {v['superpop_equal_mean']:.0f} ({v['vs_GRCh38_frac']*100:+.1f}% vs GRCh38) worst {v['worst_superpop']} {v['worst_mean']:.0f}")
print('READOUT_OK')
