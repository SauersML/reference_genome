#!/usr/bin/env python3
"""Build the median reference from per-bubble arrays: one equal vote per haplotype, exact edit distances.

usage: wrefgw2.py OUTDIR META_CSV CHR1.npz [CHR2.npz ...]   (npz from extract4.py)
Outputs in OUTDIR: builds_<chr>.npz (R = median, B0w = per-bubble mode, B1w = best single haplotype), segments.tsv,
summary.json
"""
import sys, os, csv, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('WREF_PYLIB'): sys.path.insert(0, os.environ['WREF_PYLIB'])
import kernel_allpairs
from vesper_neutral import solve_neutral
T0 = time.time(); TIMING = {}
def stage(name):
    TIMING[name] = round(time.time() - T0, 1)

SUPER = {}
for sp, pops in {'AFR': 'YRI LWK GWD MSL ESN ASW ACB ASL MKK', 'AMR': 'MXL PUR CLM PEL',
                 'EAS': 'CHB JPT CHS CDX KHV', 'EUR': 'CEU TSI FIN GBR IBS',
                 'SAS': 'GIH PJL BEB STU ITU'}.items():
    for p in pops.split():
        SUPER[p] = sp
SPS = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']
COV_MIN = 0.99
TILE = 10
SV_BP = 50


def log(*a):
    print(time.strftime('%H:%M:%SZ', time.gmtime()), *a, flush=True)


def alias_map(nall, coff, cost):
    """canon[voff[s]+a] = smallest allele index b in bubble s with identical sequence (exact ED 0)."""
    nall = nall.astype(np.int64); voff = np.concatenate([[0], np.cumsum(nall)])
    canon = np.zeros(voff[-1], np.int64)
    for A in np.unique(nall):
        idx = np.where(nall == A)[0]
        Cm = cost[coff[idx][:, None] + np.arange(A * A)].reshape(len(idx), A, A)
        canon[voff[idx][:, None] + np.arange(A)] = np.argmax(Cm == 0, axis=2)
    return canon


def remap_alias(G, canon, voff, chunk=100000):
    """Missing (-1) stays -1 and is never used as an index. Chunked to bound memory."""
    G = np.asarray(G); out = np.empty(G.shape, np.int16)
    for r0 in range(0, G.shape[0], chunk):
        g = G[r0:r0 + chunk].astype(np.int64)
        ok = g >= 0
        base = voff[r0:r0 + len(g)][:, None]
        out[r0:r0 + chunk] = np.where(ok, canon[np.where(ok, base + g, 0)], -1)
    return out


class Chrom:
    def __init__(self, d, hi):
        self.chrom = str(d['chrom'])
        self.gt = d['gt']; self.nall = d['nall'].astype(np.int64); self.coff = d['coff']; self.cost = d['cost']
        self.pos = d['pos']; self.rlen = d['rlen'].astype(np.int64); self.alen = d['alen']
        self.nS = len(self.nall)
        self.voff = np.concatenate([[0], np.cumsum(self.nall)])
        self.canon = alias_map(self.nall, self.coff, self.cost)
        self.gt = remap_alias(self.gt, self.canon, self.voff)     # sequence aliases -> one allele id (Vesper 12-14)
        self.Ghi = self.gt[:, hi]
        # training carrier counts per allele (flattened by voff)
        self.cnt = self.allele_sum(np.ones(len(hi)))
        self.groups = [(A, np.where(self.nall == A)[0]) for A in np.unique(self.nall)]
        # AMENDMENT_7 neutral tie-break key: lexicographic rank of each allele sequence within its bubble
        aseq = d['aseq']; aoff = d['aoff']; lr = np.zeros(self.voff[-1], np.int64); self.aseq = aseq; self.aoff = aoff
        for s_ in np.flatnonzero(self.nall > 1):
            v0 = self.voff[s_]; A_ = int(self.nall[s_])
            seqs = [aseq[aoff[v0 + a]:aoff[v0 + a + 1]].tobytes() for a in range(A_)]
            order = sorted(range(A_), key=lambda a: seqs[a])
            for r_, a in enumerate(order):
                lr[v0 + a] = r_
        self.lexrank = lr

    def _pick(self, score, maximize):
        """Best allele per bubble with AMENDMENT_7 ties: best score, then most carriers, then smallest sequence.
        Only training-carried alleles; bubbles with none -> -1 (missing stays missing)."""
        out = np.full(self.nS, -1, np.int64)
        for A, idx in self.groups:
            cols = self.voff[idx][:, None] + np.arange(A)
            sc = score[cols]; car = self.cnt[cols] > 0
            sc = np.where(car, sc if maximize else -sc, -np.inf)
            best = sc.max(1)
            tol = 1e-12 * np.maximum(np.abs(best), 1.0)
            tied = car & (sc >= (best - tol)[:, None])
            key = np.where(tied, self.cnt[cols] * 1e6 - self.lexrank[cols], -np.inf)
            ch = np.argmax(key, 1)
            ch[~car.any(1)] = -1
            out[idx] = ch
        return out

    def allele_sum(self, w):
        Wf = np.zeros(self.voff[-1])
        for a in range(int(self.nall.max())):
            m = self.nall > a
            if not m.any():
                break
            Wf[self.voff[:-1][m] + a] = ((self.Ghi[m] == a) * w).sum(1)
        return Wf

    def V(self, Wf):
        """V_s[b] = sum_a W_s[a] c_s(a,b)"""
        Vf = np.zeros(self.voff[-1])
        for A, idx in self.groups:
            Wm = Wf[self.voff[idx][:, None] + np.arange(A)]
            Cm = self.cost[self.coff[idx][:, None] + np.arange(A * A)].reshape(len(idx), A, A)
            Vf[self.voff[idx][:, None] + np.arange(A)] = np.einsum('na,nab->nb', Wm, Cm)
        return Vf

    def median(self, w):
        Wf = self.allele_sum(w); Vf = self.V(Wf)
        out = self._pick(Vf, maximize=False)
        # exact resolution of near-ties (Vesper rule, no epsilon in the decision): any bubble whose two best carried
        # costs are within 1e-9 relative is re-solved by solve_neutral on the exact sequences.
        near = []
        for A, idx in self.groups:
            if A < 2:
                continue
            cols = self.voff[idx][:, None] + np.arange(A)
            sc = np.where(self.cnt[cols] > 0, Vf[cols], np.inf); srt = np.sort(sc, 1)
            m = np.isfinite(srt[:, 1]) & (srt[:, 1] - srt[:, 0] <= 1e-9 * np.maximum(np.abs(srt[:, 0]), 1.0))
            near.append(idx[m])
        near = np.concatenate(near) if near else np.zeros(0, np.int64)
        for s_ in near.tolist():
            v0 = self.voff[s_]
            al = [self.aseq[self.aoff[v0 + a]:self.aoff[v0 + a + 1]].tobytes() for a in range(int(self.nall[s_]))]
            j, _ = solve_neutral(al, w, self.Ghi[s_].astype(np.int32))
            out[s_] = j
        return out, Wf, Vf

    def mode(self, Wf):
        return self._pick(Wf, maximize=True)

    def medoid(self, Vf, hapnames, Rfill):
        cov = (self.Ghi >= 0).mean(0)
        cand = np.where(cov >= COV_MIN)[0]
        rule = f'call_rate>={COV_MIN}'
        if len(cand) < 10:   # AMENDMENT_5 fallback
            cand = np.sort(np.argsort(-cov, kind='stable')[:10]); rule = 'top10_call_rate'
        assert len(cand) > 0, f'medoid: empty candidate set on {self.chrom} (no held-in haplotypes)'
        tot = np.zeros(len(cand))
        for c0 in range(0, len(cand), 32):
            cc = cand[c0:c0 + 32]
            # AMENDMENT_7: a candidate's missing bubbles cost what the median allele costs there (filled from R)
            Gc = np.where(self.Ghi[:, cc] < 0, np.maximum(Rfill, 0)[:, None], self.Ghi[:, cc]).astype(np.int64)
            tot[c0:c0 + 32] = Vf[self.voff[:-1][:, None] + Gc].sum(0)
        j = int(np.argmin(tot))
        g = self.Ghi[:, cand[j]].astype(np.int64)
        b = np.where(g < 0, Rfill, g)
        return b, {'hap': hapnames[cand[j]], 'obj': float(tot[j]), 'n_candidates': int(len(cand)), 'rule': rule,
                   'min_candidate_call_rate': float(cov[cand].min()), 'filled_from_R': int((g < 0).sum())}

    def objective(self, Vf, b):
        ok = b >= 0
        return float(Vf[self.voff[:-1][ok] + b[ok]].sum())

    def diag(self, b):
        M = (self.Ghi == b[:, None]) & (b >= 0)[:, None]   # training haps matching b (missing = no match)
        junc_ok = (M[:-1] & M[1:]).any(1)
        nt = self.nS // TILE
        tiles_ok = M[:nt * TILE].reshape(nt, TILE, -1).all(1).any(1)
        # greedy min-segment cover
        segs = []; cur = M[0].copy(); start = 0
        for s in range(1, self.nS):
            nxt = cur & M[s]
            if nxt.any():
                cur = nxt
            else:
                segs.append((start, s - 1, int(np.flatnonzero(cur)[0]) if cur.any() else -1))
                start = s; cur = M[s].copy()
        segs.append((start, self.nS - 1, int(np.flatnonzero(cur)[0]) if cur.any() else -1))
        bs = np.maximum(b, 0)
        dref = np.where(b >= 0, self.cost[self.coff[:-1] + bs * self.nall + 0], 0)
        lens = np.where(b >= 0, self.alen[self.voff[:-1] + bs], 1) - self.rlen
        Gp = np.where(self.Ghi < 0, 0, self.Ghi).astype(np.int64)
        hlen = (self.alen[self.voff[:-1][:, None] + Gp] - self.rlen[:, None]).sum(0)
        uncarried = int(((b >= 0) & (self.cnt[self.voff[:-1] + bs] == 0)).sum())
        seg_bp = np.array([self.pos[e] + self.rlen[e] - self.pos[s] for s, e, _ in segs])
        return {'novel_junctions': int((~junc_ok).sum()), 'junctions': int(len(junc_ok)),
                'novel_tiles': int((~tiles_ok).sum()), 'tiles': int(nt),
                'template_switches': len(segs) - 1, 'seg_bp_median': float(np.median(seg_bp)),
                'seg_bp_p10': float(np.percentile(seg_bp, 10)), 'seg_bp_p90': float(np.percentile(seg_bp, 90)),
                'sv_alleles_nonref': int((dref >= SV_BP).sum()), 'len_delta_vs_grch38': int(lens.sum()),
                'len_delta_training_p5_p50_p95': [float(x) for x in np.percentile(hlen, [5, 50, 95])],
                'alleles_not_training_carried': uncarried, 'uncalled_bubbles': int((b < 0).sum()),
                'uncalled_ref_bp': int(self.rlen[b < 0].sum())}, segs


def main():
    out, meta = sys.argv[1], sys.argv[2]
    npzs = sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    md = {r['sample_id']: r for r in csv.DictReader(open(meta, encoding='utf-8', errors='replace'))}
    D = [dict(np.load(f, allow_pickle=False)) for f in npzs]
    hap = list(D[0]['hap_names'])
    for d in D[1:]:
        assert list(d['hap_names']) == hap
    REFS = {'CHM13', 'GRCh38'}
    samples = sorted({h.split('#')[0] for h in hap if '#' in h} - REFS)
    pop_of = {s: md.get(s, {}).get('population_abbreviation', 'N/A') for s in samples}
    sp_of = {s: SUPER.get(pop_of[s], 'OTH') for s in samples}
    hi = np.array([i for i, h in enumerate(hap) if '#' in h and h.split('#')[0] in sp_of])
    hn_hi = [hap[i] for i in hi]
    sp_hi = np.array([sp_of[h.split('#')[0]] for h in hn_hi])
    n = len(hi); w = np.full(n, 1 / n)
    log(f'haps={len(hap)} voting={n}')

    summary = {'n_haps_held_in': n, 'haps_by_superpop_held_in': {sp: int((sp_hi == sp).sum()) for sp in SPS + ['OTH']}, 'chroms': {}}
    gf = open(f'{out}/segments.tsv', 'w'); gf.write('chrom\tbuild\tstart_pos\tend_pos\tsites\tsource_hap\tsource_superpop\n')
    for d in D:
        C = Chrom(d, hi); chrom = C.chrom; log('chrom', chrom, 'bubbles', C.nS)
        info = {'bubbles': int(C.nS), 'dropped_overlap': int(d['dropped_overlap']), 'records': int(d['n_records'])}
        Rw, Wf0, Vf0 = C.median(w); builds = {'R': Rw, 'B0w': C.mode(Wf0)}
        builds['B1w'], info['medoid_w0'] = C.medoid(Vf0, hn_hi, Rw)
        info['train_objective_w0'] = {b: C.objective(Vf0, builds[b]) for b in builds}
        stage(f'{chrom}_builds_main')
        mw = ((C.Ghi < 0) * w).sum(1)
        info['missing_weight_frac_mean'] = float(mw.mean()); info['bubbles_missing_gt10pct'] = int((mw > 0.1).sum())
        info['bubbles_all_missing_ref_fallback'] = int((C.Ghi < 0).all(1).sum())
        # kernel self-check vs solve_bubble on 20000 seeded bubbles
        rng = np.random.default_rng(20261214)
        samp = rng.choice(C.nS, min(20000, C.nS), replace=False)
        aseq = d['aseq']; aoff = d['aoff']
        ck = {'n': int(len(samp)), 'all_missing': 0}
        for o_ in ('allpairs', 'pipeline'):
            for k_ in ('bitwise_identical', 'same_index_cost_float_diff', 'float_tie_diff_index', 'mismatch'):
                ck[f'vesper_vs_{o_}_{k_}'] = 0
        def close(x, y):
            return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))
        for s_ in samp:
            al = [aseq[aoff[C.voff[s_] + a]:aoff[C.voff[s_] + a + 1]].tobytes() for a in range(int(C.nall[s_]))]
            h = C.Ghi[s_].astype(np.int32)
            vb, vc = solve_neutral(al, w, h)   # Vesper kernel + tie-neutral wrapper
            ab, ac = kernel_allpairs.solve_bubble(al, w, h)
            rb = int(Rw[s_]); rc = float(Vf0[C.voff[s_] + rb]) if rb >= 0 else 0.0
            if vb == -1:
                ck['all_missing'] += 1
                ok = (ab == -1 and rb == -1)   # AMENDMENT_7: missing stays missing
                ck['vesper_vs_allpairs_bitwise_identical' if ab == -1 else 'vesper_vs_allpairs_mismatch'] += 1
                ck['vesper_vs_pipeline_bitwise_identical' if ok else 'vesper_vs_pipeline_mismatch'] += 1
                continue
            for other, ob, oc in (('allpairs', ab, ac), ('pipeline', rb, rc)):
                if ob == vb and float(oc) == float(vc):
                    ck[f'vesper_vs_{other}_bitwise_identical'] += 1
                elif ob == vb and close(oc, vc):
                    ck[f'vesper_vs_{other}_same_index_cost_float_diff'] += 1
                elif ob != vb and close(oc, vc):
                    ck[f'vesper_vs_{other}_float_tie_diff_index'] += 1
                else:
                    ck[f'vesper_vs_{other}_mismatch'] += 1
        info['kernel_selfcheck'] = ck
        mism = ck['vesper_vs_allpairs_mismatch'] + ck['vesper_vs_pipeline_mismatch'] + ck['vesper_vs_pipeline_float_tie_diff_index']   # pipeline must equal Vesper's tie rule exactly
        log(chrom, 'kernel selfcheck', info['kernel_selfcheck'])
        if mism:
            sys.exit(f'KERNEL_MISMATCH {chrom} {mism}')
        stage(f'{chrom}_kernel_check')
        info['diag'] = {}
        for bn, b in builds.items():
            dg, segs = C.diag(b); info['diag'][bn] = dg
            if bn == 'R':
                for s, e, h in segs:
                    gf.write(f"{chrom}\t{bn}\t{C.pos[s]}\t{C.pos[e] + C.rlen[e] - 1}\t{e - s + 1}\t"
                             f"{hn_hi[h] if h >= 0 else 'NA'}\t{sp_hi[h] if h >= 0 else 'NA'}\n")
            log(chrom, bn, json.dumps(dg))
        np.savez(f'{out}/builds_{chrom}.npz', pos=C.pos, **builds)
        stage(f'{chrom}_done')
        summary['chroms'][chrom] = info
        gf.flush()
        json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1)
    gf.close()
    summary['timing_cumulative_sec'] = TIMING
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1)
    log('WREF3_DONE')


if __name__ == '__main__':
    main()
