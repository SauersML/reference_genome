#!/usr/bin/env python3
"""Aggregate per-read tables. usage: aggregate.py MAPROOT SD_TXT_GZ REFS(comma) REAL_SAMPLES(comma) SIM_SAMPLES(comma) out.json
MAPROOT/<ref>/<set>.reads.npz ; real sets: SD by the GRCh38 primary alignment (pair level); sim sets: SD by truth."""
import sys, gzip, json
import numpy as np

root, sdf, refs, real, sim, outf = sys.argv[1:7]
refs = refs.split(','); real = [x for x in real.split(',') if x]; sim = [x for x in sim.split(',') if x]
SD = {}
for line in gzip.open(sdf, 'rt'):
    f = line.split('\t')
    if f[1] in ('chr20', 'chr22'):
        SD.setdefault(int(f[1][3:]), []).append((int(f[2]), int(f[3])))
for c in SD:
    iv = sorted(SD[c]); m = [list(iv[0])]
    for a, b in iv[1:]:
        if a <= m[-1][1]:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    SD[c] = np.array(m)

def in_sd(chr_, pos1):
    out = np.zeros(len(pos1), bool)
    for c, iv in SD.items():
        sel = chr_ == c
        if not sel.any():
            continue
        s0 = pos1[sel] - 1; e0 = s0 + 150
        i = np.searchsorted(iv[:, 0], e0, side='left') - 1
        ok = i >= 0
        hit = np.zeros(sel.sum(), bool)
        hit[ok] = iv[i[ok], 1] > s0[ok]
        out[sel] = hit
    return out

res = {'real': {}, 'sim': {}}
for kind, sets in (('real', real), ('sim', sim)):
    for S in sets:
        base = dict(np.load(f'{root}/GRCh38/{S}.reads.npz'))
        if kind == 'real':
            sdr = base['mapped'] & in_sd(base['chr'], base['pos'])
            sd = np.isin(base['h'], base['h'][sdr])
        else:
            sd = in_sd(base['tchr'], base['tpos'])
        for ref in refs:
            A = base if ref == 'GRCh38' else dict(np.load(f'{root}/{ref}/{S}.reads.npz'))
            assert len(A['h']) == len(base['h']) and (A['h'] == base['h']).all() and (A['r2'] == base['r2']).all(), (S, ref)
            r = {}
            for part, m in (('all', np.ones(len(sd), bool)), ('SD', sd), ('nonSD', ~sd)):
                mp = A['mapped'][m]; q = A['mapq'][m]
                d = {'reads': int(m.sum()), 'mapped_frac': float(mp.mean()) if m.any() else None,
                     'mapq30_frac_of_mapped': float((q[mp] >= 30).mean()) if mp.any() else None,
                     'mismatch_per_base': float(A['mism'][m].sum() / max(A['alnb'][m].sum(), 1))}
                if kind == 'sim':
                    corr = A['mapped'][m] & (A['chr'][m] == A['tchr'][m]) & (np.abs(A['pos'][m] - A['tpos'][m]) <= 50)
                    q30 = mp & (q >= 30)
                    d.update({'correct_frac': float(corr.mean()) if m.any() else None,
                              'wrong_frac_of_mapq30': float((q30 & ~corr).sum() / max(q30.sum(), 1)),
                              'unmapped_frac': float((~mp).mean()) if m.any() else None})
                r[part] = d
            res[kind].setdefault(S, {})[ref] = r
            print(kind, S, ref, json.dumps(r['all']), flush=True)
json.dump(res, open(outf, 'w'), indent=1)
print('AGGREGATE_OK')
