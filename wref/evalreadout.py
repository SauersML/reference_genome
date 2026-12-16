#!/usr/bin/env python3
"""Aggregate non-HPRC eval TSVs (AMENDMENT_7 metric). usage: evalreadout.py EVALDIR OUT.json
Per ref: edits per Mb (sum edits / sum query bp) per haplotype over autosomes minus chr17 (primary) and chrX separately;
superpop-equal mean, per-superpop means, worst superpop; paired contrasts vs GRCh38 and CHM13 with a stratified
bootstrap over samples (10000 reps)."""
import sys, glob, json, collections
import numpy as np

d, outp = sys.argv[1], sys.argv[2]
rows = []
for f in glob.glob(f'{d}/*.tsv'):
    for l in open(f):
        x = l.rstrip('\n').split('\t')
        if len(x) < 12 or x[5] == 'NA':
            continue
        rows.append((x[0], x[1], x[2], x[3], x[4], int(x[5]), int(x[9]), float(x[10]), float(x[11])))
agg = collections.defaultdict(lambda: [0, 0]); sp = {}
for S, h, s_, ref, c, ql, ed, qc, tc in rows:
    part = {'chrX': 'X', 'chr17': 'chr17'}.get(c, 'primary' if c[3:].isdigit() else 'other')   # chrY, chrM: 'other'
    a = agg[(ref, part, S, h)]; a[0] += ed; a[1] += ql; sp[S] = s_
res = {}
refs = sorted({k[0] for k in agg})
for part in ('primary', 'X'):
    for ref in refs:
        per = {(S, h): v[0] / v[1] * 1e6 for (r, p, S, h), v in agg.items() if r == ref and p == part and v[1] > 0}
        by = collections.defaultdict(list)
        for (S, h), e in per.items():
            by[sp[S]].append(e)
        means = {g: float(np.mean(v)) for g, v in sorted(by.items())}
        res.setdefault(part, {})[ref] = {'n_haps': len(per), 'edits_per_Mb_superpop_equal': float(np.mean(list(means.values()))) if means else None,
                                         'by_superpop': means, 'worst': max(means, key=means.get) if means else None, 'per_hap': {f'{S}_{h}': v for (S, h), v in per.items()}}
rng = np.random.default_rng(20261214)
for part in ('primary',):
    R = res[part]; samples = sorted(sp); strata = collections.defaultdict(list)
    for S in samples:
        strata[sp[S]].append(S)
    def spe(ref, pick):
        by = collections.defaultdict(list)
        for S in pick:
            for h in ('h1', 'h2'):
                v = R[ref]['per_hap'].get(f'{S}_{h}')
                if v is not None:
                    by[sp[S]].append(v)
        return np.mean([np.mean(v) for v in by.values()])
    for a in refs:
        for b in ('GRCh38', 'CHM13'):
            if a == b or b not in R:
                continue
            common = [S for S in samples if all(f'{S}_{h}' in R[a]['per_hap'] and f'{S}_{h}' in R[b]['per_hap'] for h in ('h1', 'h2'))]
            if not common:
                continue
            pt = spe(a, common) - spe(b, common); bs = []
            for _ in range(10000):
                pick = []
                for g in strata:
                    cg = [s for s in strata[g] if s in common]
                    if cg:
                        pick += list(rng.choice(cg, len(cg), replace=True))
                bs.append(spe(a, pick) - spe(b, pick))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res.setdefault('contrasts', {})[f'{a}-{b}'] = {'diff_edits_per_Mb': float(pt), 'ci95': [float(lo), float(hi)],
                                                          'rel': float(pt / spe(b, common)), 'n_samples': len(common)}
json.dump(res, open(outp, 'w'), indent=1)
for ref in refs:
    v = res['primary'][ref]; print(f"{ref:8s} n={v['n_haps']:2d} edits/Mb (superpop-equal) {v['edits_per_Mb_superpop_equal']:.1f}  by {v['by_superpop']}")
for k, v in res.get('contrasts', {}).items():
    print(k, f"{v['diff_edits_per_Mb']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] rel {v['rel'] * 100:+.1f}%")
print('EVALREADOUT_OK')
