#!/usr/bin/env python3
"""WREF analysis under AMENDMENT_1+4 (weighted median over graph walks; exact-ED costs from extract3; kernel self-check;
K PSD clip; missingness report; per-stage timing).

usage: wref2.py OUTDIR META_CSV CHR1.npz [CHR2.npz ...]   (npz from extract2.py)
Outputs in OUTDIR: holdout.tsv, weights.tsv, weightsets.json, builds_<chr>.npz, edits.tsv, diag.tsv, segments.tsv,
summary.json
"""
import sys, os, csv, json, hashlib, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('WREF_PYLIB'): sys.path.insert(0, os.environ['WREF_PYLIB'])
import kernel, kernel_allpairs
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
STRESS_POP = 'GWD'


def log(*a):
    print(time.strftime('%H:%M:%SZ', time.gmtime()), *a, flush=True)


def simplex_proj(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.arange(1, len(v) + 1)
    r = k[u - css / k > 0][-1]
    return np.maximum(v - css[r - 1] / r, 0)


def solve_w(K, lam, iters=200000, tol=1e-9):
    """FISTA projected gradient on the simplex; returns w, Frank-Wolfe gap, iterations."""
    n = len(K)
    Q = K + lam * np.eye(n)
    L = 2 * np.linalg.eigvalsh(Q)[-1]
    w = np.full(n, 1 / n); y = w.copy(); t = 1.0
    it = 0
    for it in range(iters):
        g = 2 * Q @ y
        wn = simplex_proj(y - g / L)
        tn = (1 + math.sqrt(1 + 4 * t * t)) / 2
        y = wn + (t - 1) / tn * (wn - w)
        w, t = wn, tn
        if it % 200 == 0:
            gw = 2 * Q @ w
            if float(w @ gw - gw.min()) < tol:
                break
    gw = 2 * Q @ w
    return w, float(w @ gw - gw.min()), it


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
        self.n_exact_resolved = int(len(near))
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

    def edits(self, g, b):
        ok = (g >= 0) & (b >= 0)
        g = g.astype(np.int64)
        return int(self.cost[self.coff[:-1][ok] + g[ok] * self.nall[ok] + b[ok]].sum()), int(ok.sum())

    def diag(self, b, hap_sp):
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


def compute_weights(out, num, den, n, hn_hi, sp_hi, pop_hi):
    """K finalize + PSD clip + all weightings (moved from main; identical code)."""
    K = num / np.maximum(den, 1); np.fill_diagonal(K, 1.0); K = (K + K.T) / 2
    ev, U = np.linalg.eigh(K)
    k_min_raw = float(ev[0]); clipped_mass = float(-ev[ev < 0].sum())
    if ev[0] < 0:   # AMENDMENT_4 pre-specified fix: nearest PSD (clip negative eigenvalues)
        K = (U * np.maximum(ev, 0)) @ U.T; K = (K + K.T) / 2
    log(f'K: offdiag mean {K[~np.eye(n, dtype=bool)].mean():.5f} raw min eig {k_min_raw:.3e} clipped mass {clipped_mass:.3e}')
    ev = np.array([k_min_raw]); stage('K')
    np.save(f'{out}/K.npy', K)

    ws = {}; winfo = {}
    for nm, lam in [('w0', 0.0), ('l01', 0.01), ('l1', 0.1)]:
        t_ = time.time(); w, gap, it = solve_w(K, lam); ws[nm] = w; winfo[nm] = {'lambda': lam, 'kkt_gap': gap, 'iters': it, 'sec': round(time.time() - t_, 1)}
    ws['uniform'] = np.full(n, 1 / n)
    spe = np.zeros(n)
    for sp in SPS:
        m = sp_hi == sp; spe[m] = 0.2 / m.sum()
    ws['spequal'] = spe
    # stress: duplicate STRESS_POP haplotypes
    gidx = np.where(pop_hi == STRESS_POP)[0]
    is_smoke = os.path.basename(os.path.normpath(out)).startswith('smoke')
    for f_ in (10, 100):
        if f_ == 100 and not is_smoke:   # lead 12-14: 100x stress is a property check, run once in smoke only
            log('dup100 SKIPPED (property check run once in smoke; lead decision)'); winfo['dup100'] = {'skipped': 'run in smoke only'}
            continue
        rep = np.concatenate([np.arange(n)] + [gidx] * (f_ - 1))
        t_ = time.time(); w, gap, it = solve_w(K[np.ix_(rep, rep)], 0.0, iters=50000)
        wo = np.bincount(rep, weights=w, minlength=n)
        ws[f'dup{f_}'] = wo; winfo[f'dup{f_}'] = {'lambda': 0.0, 'kkt_gap': gap, 'iters': it, 'dim': int(len(rep)), 'sec': round(time.time() - t_, 1)}
        log(f'dup{f_} solved in {time.time() - t_:.0f}s')
    # leave-one-out on top-5 weight haplotypes
    top5 = np.argsort(-ws['w0'])[:5]
    for k, i in enumerate(top5):
        keep = np.array([j for j in range(n) if j != i])
        w, gap, it = solve_w(K[np.ix_(keep, keep)], 0.0)
        wo = np.zeros(n); wo[keep] = w
        ws[f'loo{k+1}'] = wo; winfo[f'loo{k+1}'] = {'dropped': hn_hi[i], 'kkt_gap': gap, 'iters': it}
    for nm, w in ws.items():
        winfo.setdefault(nm, {})
        winfo[nm].update({'Neff': float(1 / np.sum(w ** 2)), 'D': float(1 - w @ K @ w),
                          'by_superpop': {sp: float(w[sp_hi == sp].sum()) for sp in SPS + ['OTH']},
                          f'{STRESS_POP}_total': float(w[gidx].sum())})
        log(nm, 'Neff', round(winfo[nm]['Neff'], 1), 'gap', winfo[nm].get('kkt_gap'))
    with open(f'{out}/weights.tsv', 'w') as f:
        f.write('hap\tpop\tsuperpop\t' + '\t'.join(ws) + '\n')
        for k in range(n):
            f.write(f'{hn_hi[k]}\t{pop_hi[k]}\t{sp_hi[k]}\t' + '\t'.join(f'{ws[m][k]:.6g}' for m in ws) + '\n')
    json.dump(winfo, open(f'{out}/weightsets.json', 'w'), indent=1)
    np.savez(f'{out}/weights_full.npz', hap=np.array(hn_hi), **ws)   # full binary64 (TSV is 6 digits, display only)
    stage('weights')
    return ws, winfo, K, k_min_raw, clipped_mass

MODE = os.environ.get('WREF_MODE', 'all')


def main():
    out, meta = sys.argv[1], sys.argv[2]
    npzs = sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    if MODE == 'weights':   # genome-wide: sum per-chromosome K parts, solve weights once
        P = [np.load(f) for f in npzs]
        hn_hi = list(P[0]['hn_hi']); sp_hi = P[0]['sp_hi']; pop_hi = P[0]['pop_hi']
        for p in P[1:]:
            assert list(p['hn_hi']) == hn_hi
        num = sum(p['num'] for p in P); den = sum(p['den'] for p in P); n = len(hn_hi)
        kchr = {}
        for p in P:
            kchr.update(json.loads(str(p['kchr'])))
        ws, winfo, K, k_min_raw, clipped_mass = compute_weights(out, num, den, n, hn_hi, sp_hi, pop_hi)
        json.dump({'K_min_eig_raw': k_min_raw, 'K_clipped_mass': clipped_mass, 'K_clipped_frac_of_trace': clipped_mass / n,
                   'K_per_chrom': kchr, 'chroms_in_K': [str(p['chrom']) for p in P], 'timing': TIMING},
                  open(f'{out}/weights_summary.json', 'w'), indent=1)
        log('WEIGHTS_DONE'); return
    md = {r['sample_id']: r for r in csv.DictReader(open(meta, encoding='utf-8', errors='replace'))}
    D = [dict(np.load(f, allow_pickle=False)) for f in npzs]
    hap = list(D[0]['hap_names'])
    for d in D[1:]:
        assert list(d['hap_names']) == hap
    REFS = {'CHM13', 'GRCh38'}
    samples = sorted({h.split('#')[0] for h in hap if '#' in h} - REFS)
    pop_of = {s: md.get(s, {}).get('population_abbreviation', 'N/A') for s in samples}
    sp_of = {s: SUPER.get(pop_of[s], 'OTH') for s in samples}
    fam = {s: (md.get(s, {}).get('family_id') or s) for s in samples}
    held = set()   # AMENDMENT_7: no hold-out (loop below kept only for structure; need = 0)
    for sp in SPS:
        units = sorted({fam[s] for s in samples if sp_of[s] == sp},
                       key=lambda u: hashlib.sha256(('wref-holdout-v1:' + u).encode()).hexdigest())
        need = 0; got = 0
        for u in units:
            if got >= need:
                break
            mem = [s for s in samples if fam[s] == u]
            held.update(mem); got += len(mem)
    with open(f'{out}/holdout.tsv', 'w') as f:
        f.write('sample\tpop\tsuperpop\theld_out\n')
        for s in samples:
            f.write(f'{s}\t{pop_of[s]}\t{sp_of[s]}\t{int(s in held)}\n')
    hi = np.array([i for i, h in enumerate(hap) if '#' in h and h.split('#')[0] in sp_of and h.split('#')[0] not in held])
    ho = np.array([i for i, h in enumerate(hap) if '#' in h and h.split('#')[0] in held])
    assert not (set(hi.tolist()) & set(ho.tolist()))
    ichm = hap.index('CHM13#1') if 'CHM13#1' in hap else None
    hn_hi = [hap[i] for i in hi]
    sp_hi = np.array([sp_of[h.split('#')[0]] for h in hn_hi]); pop_hi = np.array([pop_of[h.split('#')[0]] for h in hn_hi])
    log(f'haps={len(hap)} held_in={len(hi)} held_out={len(ho)} held_out_samples={len(held)}')

    if os.environ.get('WREF_EQUAL_VOTE'):   # AMENDMENT_9: one vote per HPRC haplotype, no K / QP
        n = len(hi); ws = {'w0': np.full(n, 1 / n), 'uniform': np.full(n, 1 / n)}; winfo = {'w0': {'equal_vote': True}}
        k_min_raw = float('nan'); clipped_mass = float('nan'); ev = np.array([k_min_raw]); kchr = {}
        log('AMENDMENT_9 equal vote: w = 1/%d' % n)
    elif MODE == 'build':   # genome-wide: fixed weights from the weights job
        wd = os.environ['WREF_WEIGHTS_DIR']
        wl = open(f'{wd}/weights.tsv').read().splitlines(); hdr = wl[0].split('\t')
        assert [l.split('\t')[0] for l in wl[1:]] == hn_hi, 'weights.tsv haplotypes differ from this chromosome\'s held-in set'
        wz = np.load(f'{wd}/weights_full.npz')
        assert list(wz['hap']) == hn_hi
        ws = {c: wz[c] for c in wz.files if c != 'hap'}
        K = np.load(f'{wd}/K.npy'); kj = json.load(open(f'{wd}/weights_summary.json'))
        k_min_raw = kj['K_min_eig_raw']; clipped_mass = kj['K_clipped_mass']; ev = np.array([k_min_raw]); kchr = kj.get('K_per_chrom', {})
        n = len(hi); log('build mode: weights from', wd)
    else:
        # ---- K: uncentered same-traversal fraction over all bubbles ----
        n = len(hi); num = np.zeros((n, n)); den = np.zeros((n, n)); kchr = {}
        for d in D:
            num0 = num.copy(); den0 = den.copy()
            nall_ = d['nall'].astype(np.int64); voff_ = np.concatenate([[0], np.cumsum(nall_)])
            G = remap_alias(d['gt'], alias_map(nall_, d['coff'], d['cost']), voff_)[:, hi]; nall = d['nall']
            for c0 in range(0, len(G), 200000):
                g = G[c0:c0 + 200000]; na = nall[c0:c0 + 200000]
                v = (g >= 0).astype(np.float32); den += v.T @ v
                for a in range(int(na.max())):
                    m = na > a
                    if not m.any():
                        break
                    X = (g[m] == a).astype(np.float32)
                    if X.any():
                        num += X.T @ X
            Kc = (num - num0) / np.maximum(den - den0, 1); np.fill_diagonal(Kc, 1.0); Kc = (Kc + Kc.T) / 2
            evc = np.linalg.eigvalsh(Kc); cm = float(-evc[evc < 0].sum())
            kchr[str(d['chrom'])] = {'min_eig': float(evc[0]), 'clipped_mass': cm, 'clipped_frac_of_trace': cm / n,
                                     'flag_gt_3pct': bool(cm / n > 0.03)}
            log('K', str(d['chrom']), kchr[str(d['chrom'])])
        if MODE == 'kpart':
            c_ = str(D[0]['chrom'])
            np.savez(f'{out}/kpart_{c_}.npz', num=num, den=den, hn_hi=np.array(hn_hi), sp_hi=sp_hi, pop_hi=pop_hi, chrom=np.array(c_), kchr=np.array(json.dumps(kchr)))
            log('KPART_DONE', c_); return
        ws, winfo, K, k_min_raw, clipped_mass = compute_weights(out, num, den, n, hn_hi, sp_hi, pop_hi)
        ev = np.array([k_min_raw])

    summary = {'amendment_sha256_expected': {'A1': '363d4fea', 'A4': 'aeb74e0c', 'A7': '397d19c2'},
               'n_haps_held_in': int(n), 'n_haps_held_out': int(len(ho)),
               'haps_by_superpop_held_in': {sp: int((sp_hi == sp).sum()) for sp in SPS + ['OTH']},
               'K_min_eig_raw': float(ev[0]), 'K_clipped_mass': clipped_mass, 'K_clipped_frac_of_trace': clipped_mass / n,
               'K_per_chrom': kchr, 'chroms': {}}
    ef = open(f'{out}/edits.tsv', 'w'); ef.write('chrom\thap\tsuperpop\tpop\tbuild\tedits\tsites_scored\n')
    gf = open(f'{out}/segments.tsv', 'w'); gf.write('chrom\tbuild\tstart_pos\tend_pos\tsites\tsource_hap\tsource_superpop\n')
    for d in D:
        C = Chrom(d, hi); chrom = C.chrom; log('chrom', chrom, 'bubbles', C.nS)
        builds = {}
        if ichm is not None:
            pass   # AMENDMENT_7: CHM13 is a comparator as real T2T sequence, not a graph path
        info = {'bubbles': int(C.nS), 'dropped_overlap': int(d['dropped_overlap']), 'records': int(d['n_records'])}
        Rw, Wf0, Vf0 = C.median(ws['w0']); builds['R'] = Rw
        builds['B0w'] = C.mode(Wf0)
        builds['B1w'], info['medoid_w0'] = C.medoid(Vf0, hn_hi, Rw)
        Ru, Wfu, Vfu = C.median(ws['uniform']); builds['BMu'] = Ru
        builds['B0u'] = C.mode(Wfu)
        builds['B1u'], info['medoid_uniform'] = C.medoid(Vfu, hn_hi, Ru)
        info['train_objective_w0'] = {b: C.objective(Vf0, builds[b]) for b in builds}
        stage(f'{chrom}_builds_main')
        # missingness (AMENDMENT_4)
        mw = ((C.Ghi < 0) * ws['w0']).sum(1)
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
            vb, vc = solve_neutral(al, ws['w0'], h)   # Vesper kernel + tie-neutral wrapper
            ab, ac = kernel_allpairs.solve_bubble(al, ws['w0'], h)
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
        for nm in ws:
            if nm in ('w0', 'uniform'):
                continue
            b, _, _ = C.median(ws[nm]); builds['R_' + nm] = b
            info.setdefault('R_change_frac', {})[nm] = float((b != Rw).mean())
        info['diag'] = {}
        for bn in ['R', 'BMu', 'B0w', 'B0u', 'B1w', 'B1u']:
            if bn not in builds:
                continue
            dg, segs = C.diag(builds[bn], sp_hi); info['diag'][bn] = dg
            if bn in ('R', 'BMu'):
                for s, e, h in segs:
                    gf.write(f"{chrom}\t{bn}\t{C.pos[s]}\t{C.pos[e] + C.rlen[e] - 1}\t{e - s + 1}\t"
                             f"{hn_hi[h] if h >= 0 else 'NA'}\t{sp_hi[h] if h >= 0 else 'NA'}\n")
            log(chrom, bn, json.dumps(dg))
        # (no held-out haplotypes under AMENDMENT_7; evaluation is on non-HPRC assemblies)
        for i in ho:
            g = C.gt[:, i]; s = hap[i].split('#')[0]
            for bn, b in builds.items():
                e, ns = C.edits(g, b)
                ef.write(f'{chrom}\t{hap[i]}\t{sp_of[s]}\t{pop_of[s]}\t{bn}\t{e}\t{ns}\n')
        np.savez(f'{out}/builds_{chrom}.npz', pos=C.pos, **builds)
        stage(f'{chrom}_done')
        summary['chroms'][chrom] = info
        ef.flush(); gf.flush()
        json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1)
    ef.close(); gf.close()
    summary['timing_cumulative_sec'] = TIMING
    json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1)
    log('WREF3_DONE')


if __name__ == '__main__':
    main()
