#!/usr/bin/env python3
"""AMENDMENT_1 exact check: per-bubble DP choice vs brute-force exact weighted-ED optimum on small regions.

usage: bf.py OUTDIR VCF BASE_FASTA BCFTOOLS SAMTOOLS NREG CHR.npz [CHR.npz ...]
Needs OUTDIR/weights.tsv (column w0) and OUTDIR/builds_<chr>.npz from wref2.py. Writes OUTDIR/bf.tsv + bf.json.
"""
import sys, os, json, subprocess, itertools, random
import numpy as np
from multiprocessing import Pool

SEED = 20261214; NB = 3; SPAN = 2000; PROD = 512; ALEN = 2000; FL = 50


def myers_ed(a, b):
    """Global edit distance (Myers/Hyyro bit-vector), a = pattern."""
    m = len(a)
    if m == 0:
        return len(b)
    if len(b) == 0:
        return m
    peq = {}
    for i, c in enumerate(a):
        peq[c] = peq.get(c, 0) | (1 << i)
    mask = (1 << m) - 1; high = 1 << (m - 1)
    Pv, Mv, score = mask, 0, m
    for c in b:
        Eq = peq.get(c, 0)
        Xv = Eq | Mv
        Xh = ((((Eq & Pv) + Pv) & mask) ^ Pv) | Eq
        Ph = Mv | (~(Xh | Pv) & mask)
        Mh = Pv & Xh
        if Ph & high:
            score += 1
        elif Mh & high:
            score -= 1
        Ph = ((Ph << 1) | 1) & mask
        Mh = (Mh << 1) & mask
        Pv = Mh | (~(Xv | Ph) & mask)
        Mv = Ph & Xv
    return score


def dp_ed(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def selftest():
    rng = random.Random(1)
    for _ in range(300):
        a = ''.join(rng.choice('ACGT') for _ in range(rng.randint(0, 40)))
        b = ''.join(rng.choice('ACGT') for _ in range(rng.randint(0, 40)))
        assert myers_ed(a, b) == dp_ed(a, b), (a, b)
    a = ''.join(rng.choice('ACGT') for _ in range(300)); b = a[:100] + 'GG' + a[130:]
    assert myers_ed(a, b) == dp_ed(a, b)
    print('MYERS_SELFTEST_OK', flush=True)


def job(args):
    rid, combos_seqs, hap_seqs, hap_w, dp_idx = args
    objs = []
    for s in combos_seqs:
        objs.append(sum(w * myers_ed(s, h) for h, w in zip(hap_seqs, hap_w)))
    objs = np.array(objs)
    return rid, float(objs.min()), float(objs[dp_idx]), int(np.argmin(objs)), len(objs)


def main():
    out, vcf, fa, BCF, SAM, nreg = sys.argv[1:7]; nreg = int(nreg); npzs = sys.argv[7:]
    selftest()
    wt = {}
    lines = open(f'{out}/weights.tsv').read().splitlines()
    hdr = lines[0].split('\t'); wi = hdr.index('w0')
    for l in lines[1:]:
        f = l.split('\t'); wt[f[0]] = float(f[wi])
    rng = random.Random(SEED)
    tasks = []; meta = []
    per = [nreg // len(npzs) + (1 if k < nreg % len(npzs) else 0) for k in range(len(npzs))]
    for npzf, nr in zip(npzs, per):
        d = np.load(npzf); chrom = str(d['chrom'])
        hap = list(d['hap_names']); hi = np.array([hap.index(h) for h in wt])
        w = np.array([wt[h] for h in wt])
        pos = d['pos']; rlen = d['rlen'].astype(np.int64); nall = d['nall'].astype(np.int64)
        alen = d['alen']; voff = np.concatenate([[0], np.cumsum(nall)])
        R = np.load(f'{out}/builds_{chrom}.npz')['R']
        G = d['gt'][:, hi]
        end = pos + rlen - 1
        nS = len(pos)
        elig = []
        for s in range(1, nS - NB):
            e = s + NB - 1
            if end[e] - pos[s] + 1 > SPAN or pos[s] - end[s - 1] <= FL or pos[e + 1] - end[e] <= FL:
                continue
            ok = True; prod = 1
            for t in range(s, e + 1):
                carried = np.unique(G[t][G[t] >= 0])
                if alen[voff[t]:voff[t + 1]].max() > ALEN:
                    ok = False; break
                prod *= max(len(carried), 1)
            if ok and 4 <= prod <= PROD:
                elig.append(s)
        pick = sorted(rng.sample(elig, min(nr, len(elig))))
        print(chrom, 'eligible', len(elig), 'picked', len(pick), flush=True)
        for s in pick:
            e = s + NB - 1
            lo, hi_ = pos[s] - FL, end[e] + FL
            refseq = subprocess.run([SAM, 'faidx', fa, f'{chrom}:{lo}-{hi_}'], capture_output=True, text=True).stdout
            refseq = ''.join(refseq.split('\n')[1:]).upper()
            q = subprocess.run([BCF, 'query', '-r', f'{chrom}:{pos[s]}-{pos[e]}', '-f', '%POS\t%REF\t%ALT\n', vcf],
                               capture_output=True, text=True).stdout.split('\n')
            al = {}
            for l in q:
                if l:
                    p, r, a = l.split('\t'); al.setdefault(int(p), [r] + (a.split(',') if a != '.' else []))
            sites = list(range(s, e + 1))
            alle = [al[int(pos[t])] for t in sites]
            for t, A in zip(sites, alle):
                assert len(A) == nall[t], (chrom, pos[t])
                assert refseq[pos[t] - lo: pos[t] - lo + rlen[t]] == A[0].upper(), ('REF mismatch', chrom, pos[t])

            def spell(choice):
                seq = []; cur = lo
                for t, A, c in zip(sites, alle, choice):
                    seq.append(refseq[cur - lo: pos[t] - lo]); seq.append(A[c].upper()); cur = pos[t] + rlen[t]
                seq.append(refseq[cur - lo:])
                return ''.join(seq)
            full = (G[sites] >= 0).all(0)
            hs = {}
            for j in np.where(full)[0]:
                k = spell([int(G[t, j]) for t in sites]); hs[k] = hs.get(k, 0) + w[j]
            hap_seqs = list(hs); hap_w = [hs[k] for k in hap_seqs]
            carried = [sorted(set(int(x) for x in G[t][G[t] >= 0])) for t in sites]
            combos = list(itertools.product(*carried))
            dpc = tuple(int(R[t]) for t in sites)
            if dpc not in combos:
                combos.append(dpc)
            tasks.append((len(meta), [spell(c) for c in combos], hap_seqs, hap_w, combos.index(dpc)))
            meta.append({'chrom': chrom, 'pos': int(pos[s]), 'combos': len(combos), 'distinct_haps': len(hap_seqs),
                         'w_full': float(sum(hap_w)), 'dp_choice': dpc})
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))) as P:
        res = P.map(job, tasks, chunksize=1)
    rows = []
    for rid, opt, dpo, am, nc in res:
        m = meta[rid]; m.update({'opt': opt, 'dp_obj': dpo, 'gap_rel': (dpo - opt) / opt if opt > 0 else 0.0,
                                 'dp_exact_optimal': bool(dpo <= opt + 1e-9)})
        rows.append(m)
    with open(f'{out}/bf.tsv', 'w') as f:
        f.write('chrom\tpos\tcombos\tdistinct_haps\topt\tdp_obj\tgap_rel\tdp_exact_optimal\n')
        for m in rows:
            f.write(f"{m['chrom']}\t{m['pos']}\t{m['combos']}\t{m['distinct_haps']}\t{m['opt']:.6g}\t{m['dp_obj']:.6g}\t{m['gap_rel']:.4g}\t{int(m['dp_exact_optimal'])}\n")
    g = np.array([m['gap_rel'] for m in rows])
    summ = {'regions': len(rows), 'dp_exact_optimal_frac': float(np.mean([m['dp_exact_optimal'] for m in rows])) if rows else None,
            'gap_rel_mean': float(g.mean()) if len(g) else None, 'gap_rel_max': float(g.max()) if len(g) else None}
    json.dump(summ, open(f'{out}/bf.json', 'w'), indent=1)
    print('BF_DONE', json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
