#!/usr/bin/env python3
"""AMENDMENT_8 panel-only bubbles from one per-chromosome MC GBZ (via `vg convert -f`): HPRC walks only.
usage: vg convert -f CHR.gbz | panel.py CHROM OUTPREFIX
Writes OUTPREFIX.records.tsv (extract format: CHROM POS A0 A1,A2.. GT...; alleles sorted by sequence, '' allowed; POS is
1-based in the skeleton with allele 0 filled in, so records never overlap; block numbers are in skel.npz rec_block),
OUTPREFIX.samples.txt, OUTPREFIX.skel.npz (sequence between records: invariant anchor runs), OUTPREFIX.stats.json.

Anchors: nodes visited at most once per haplotype, in one orientation by all, by >= 2 haplotypes; ordered by the walks
(cycles in the anchor-succession graph dropped); kept only if every walk whose anchor range spans them visits them.
Blocks between consecutive anchors: allele = the walk's steps between them; a haplotype with no walk containing both
anchors is missing. Invariant blocks go into the skeleton; others become records. Walks are oriented so that most of
their bp run forward (a label; consistency across haplotypes is what is required)."""
import sys, json, time, hashlib
import numpy as np

REFNAMES = {'GRCh38', 'CHM13', 'grch38', 'chm13'}
T0 = time.time()
def log(*a):
    print(f'{time.time() - T0:8.1f}s', *a, file=sys.stderr, flush=True)

chrom, outp = sys.argv[1], sys.argv[2]
ids_l, seqs_l = [], []
walks = []   # (hap, steps int64, orient bool(rev))
import os as _os_
chm_walks = []
TR = str.maketrans('<>', '  ')
for line in sys.stdin:
    t = line[0]
    if t == 'S':
        f = line.rstrip('\n').split('\t'); ids_l.append(int(f[1])); seqs_l.append(f[2].encode())
    elif t == 'W':
        f = line.rstrip('\n').split('\t')
        if f[1] in REFNAMES:
            if f[1] in ('CHM13', 'chm13') and _os_.environ.get('WREF_DIAG_ONLY'):   # annotation only, never in the rule
                chm_walks.append(np.fromstring(f[6].translate(TR), dtype=np.int64, sep=' '))
            continue
        w = f[6]
        st = np.fromstring(w.translate(TR), dtype=np.int64, sep=' ')
        b = np.frombuffer(w.encode(), dtype=np.uint8)
        rev = b[(b == 60) | (b == 62)] == 60          # '<' = 60
        walks.append((f'{f[1]}#{f[2]}', st, rev))
    elif t == 'P':
        f = line.split('\t', 2)
        if f[1].split('#')[0] not in REFNAMES:
            sys.exit('unexpected P line for a non-reference path: ' + f[1][:80])
log('parsed', len(ids_l), 'nodes', len(walks), 'HPRC walks')
ids = np.array(ids_l); order = np.argsort(ids); ids = ids[order]
seqs = [seqs_l[i] for i in order]; del seqs_l, ids_l
nlen = np.array([len(s) for s in seqs], dtype=np.int64)
def idx(x):
    return np.searchsorted(ids, x)
haps = sorted({h for h, _, _ in walks}); hidx = {h: i for i, h in enumerate(haps)}; H = len(haps)
W = []
for h, st, rev in walks:
    n = idx(st)
    if nlen[n][rev].sum() * 2 > nlen[n].sum():      # orient walk so most bp run forward
        n = n[::-1]; rev = ~rev[::-1]
    W.append((hidx[h], n, rev))
del walks
N = len(ids)
# candidate anchors
allh = np.concatenate([np.full(len(n), h, np.int64) for h, n, _ in W]); alln = np.concatenate([n for _, n, _ in W])
allr = np.concatenate([r for _, _, r in W])
key = allh * N + alln
uk, cnt = np.unique(key, return_counts=True)
multi = np.zeros(N, bool); multi[(uk[cnt > 1] % N)] = True
nh = np.bincount(uk % N, minlength=N)
fw = np.bincount(alln[~allr], minlength=N) > 0; rv = np.bincount(alln[allr], minlength=N) > 0
cand = (~multi) & (nh >= 2) & ~(fw & rv)
anc_rev = rv & ~fw                                   # anchor traversed reverse by every visiting haplotype
del allh, alln, allr, key, uk, cnt
log('candidates', int(cand.sum()))
# ---- AMENDMENT_10 candidate rule: order from repeated adjacency; intact pieces; F among long walks; supported skips merge
import os as _os
MINW = int(_os.environ.get('WREF_MIN_WALK_BP', '1000000'))
F_USE = float(_os.environ.get('WREF_ANCHOR_F', '0.95'))
SUP = 2                                    # an adjacency (or skip) counts if >= 2 walks traverse it
def tarjan(nodes, adj):
    index = {}; low = {}; onst = set(); stack = []; bad_ = set(); counter = 0
    for v0 in nodes:
        if v0 in index:
            continue
        work = [(v0, 0)]
        while work:
            v, i = work.pop()
            if i == 0:
                index[v] = low[v] = counter; counter += 1; stack.append(v); onst.add(v)
            nb = adj.get(v, []); rec = False
            while i < len(nb):
                w = nb[i]; i += 1
                if w not in index:
                    work.append((v, i)); work.append((w, 0)); rec = True; break
                elif w in onst:
                    low[v] = min(low[v], index[w])
            if rec:
                continue
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop(); onst.discard(w); comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    bad_.update(comp)
            if work:
                u = work[-1][0]; low[u] = min(low[u], low[v])
    return bad_
comp_bad = set()
for it_ in range(10):
    src, dst = [], []
    for _, n, _ in W:
        c = n[cand[n]]
        if len(c) > 1:
            src.append(c[:-1]); dst.append(c[1:])
    Eall = np.stack([np.concatenate(src), np.concatenate(dst)], 1) if src else np.zeros((0, 2), np.int64)
    E, ecnt = np.unique(Eall, axis=0, return_counts=True) if len(Eall) else (Eall, np.zeros(0, np.int64))
    E = E[ecnt >= SUP]
    adj = {}
    for a, b in E.tolist():
        adj.setdefault(a, []).append(b)
    bd = tarjan(np.flatnonzero(cand).tolist(), adj)
    log('order iteration', it_, 'candidates', int(cand.sum()), 'supported edges', len(E), 'cycle nodes', len(bd))
    if not bd:
        break
    comp_bad |= bd; cand[list(bd)] = False
supkey = set((E[:, 0] * N + E[:, 1]).tolist())
indeg = np.bincount(E[:, 1], minlength=N); indeg0 = indeg.copy()
# AMENDMENT_11 linear extension: ready nodes are taken in order of their mean position (bp from walk start) over the long
# walks visiting them, then node index; walk-derived, so parts with no supported edge between them follow the walks.
import heapq as _hq
_psum = np.zeros(N); _pcnt = np.zeros(N)
for _h, n, _ in W:
    if nlen[n].sum() < int(_os_.environ.get('WREF_MIN_WALK_BP', '1000000')):
        continue
    cs_ = np.concatenate([[0], np.cumsum(nlen[n])])[:-1]
    m_ = cand[n]; _psum += np.bincount(n[m_], weights=cs_[m_], minlength=N); _pcnt += np.bincount(n[m_], minlength=N)
meanpos = np.where(_pcnt > 0, _psum / np.maximum(_pcnt, 1), np.inf)
topo = np.full(N, -1, np.int64); k = 0
if _os_.environ.get('WREF_ORDER', 'meanpos') == 'rev':           # order B of the tie-order test (reversed ready ties)
    q = [int(v) for v in np.flatnonzero(cand & (indeg == 0))][::-1]
    while q:
        v = q.pop(); topo[v] = k; k += 1
        for w in reversed(adj.get(v, [])):
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
elif _os_.environ.get('WREF_ORDER', 'meanpos') == 'lifo':          # order A (AMENDMENT_10/10a), kept for comparison only
    q = [int(v) for v in np.flatnonzero(cand & (indeg == 0))]
    while q:
        v = q.pop(); topo[v] = k; k += 1
        for w in adj.get(v, []):
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
else:
    q = [(meanpos[v], v) for v in np.flatnonzero(cand & (indeg == 0)).tolist()]; _hq.heapify(q)
    while q:
        _, v = _hq.heappop(q); topo[v] = k; k += 1
        for w in adj.get(v, []):
            indeg[w] -= 1
            if indeg[w] == 0:
                _hq.heappush(q, (meanpos[w], w))
assert (topo[cand] >= 0).all()
rank_nodes = np.flatnonzero(cand)[np.argsort(topo[cand])]; rank = np.full(N, -1, np.int64); rank[rank_nodes] = np.arange(len(rank_nodes))
# per walk: candidate positions and intact-piece ids (a piece breaks at any unsupported adjacency)
WP = []; SUPARR = np.sort(np.fromiter(supkey, np.int64, len(supkey)))
for _, n, _ in W:
    cp = np.flatnonzero(cand[n]); c = n[cp]
    if len(c) > 1:
        ok_ = np.isin(c[:-1] * N + c[1:], SUPARR) & (rank[c[1:]] > rank[c[:-1]])
        piece = np.concatenate([[0], np.cumsum(~ok_)])
    else:
        piece = np.zeros(len(c), np.int64)
    WP.append((cp, piece))
nc = len(rank_nodes); span = np.zeros(nc + 1, np.int64); visit = np.zeros(nc, np.int64); nlong = 0; wdiag = []
for wi_, (h_, n, _) in enumerate(W):
    if nlen[n].sum() < MINW:
        continue
    cp, piece = WP[wi_]
    if len(cp) < 1:
        continue
    nlong += 1; r = rank[n[cp]]; visit[r] += 1
    # reach of this WALK = union of its intact pieces' rank ranges (counted once per walk; AMENDMENT_10a erratum)
    st_ = np.concatenate([[0], np.flatnonzero(np.diff(piece)) + 1])
    iv = sorted(zip(np.minimum.reduceat(r, st_).tolist(), np.maximum.reduceat(r, st_).tolist()))
    cs_, ce_ = iv[0]
    for a_, b_ in iv[1:]:
        if a_ <= ce_ + 1:
            ce_ = max(ce_, b_)
        else:
            span[cs_] += 1; span[ce_ + 1] -= 1; cs_, ce_ = a_, b_
    span[cs_] += 1; span[ce_ + 1] -= 1
    wdiag.append((haps[h_], int(len(n)), int(nlen[n].sum()), int(len(cp)), int(len(np.unique(piece))), int((np.diff(r) > 0).all())))
span = np.cumsum(span)[:nc]
# unit test (lead 12-14): under 10a a walk can never veto a node it visits through its own pieces.
# (1) globally every visit lies inside its walk's reach, counted once: visit <= span everywhere;
# (2) per walk, on 20 seeded long walks: its own reach contribution is exactly 1 at every rank it visits.
selfveto_global = int((visit > span).sum())
rs_ = np.random.default_rng(20261214); longw = [i for i, (h_, n, _) in enumerate(W) if nlen[n].sum() >= MINW and len(WP[i][0])]
selfveto_walk = 0
for wi_ in rs_.choice(longw, min(20, len(longw)), replace=False).tolist():
    cp, piece = WP[wi_]; r = rank[W[wi_][1][cp]]
    st_ = np.concatenate([[0], np.flatnonzero(np.diff(piece)) + 1])
    iv = sorted(zip(np.minimum.reduceat(r, st_).tolist(), np.maximum.reduceat(r, st_).tolist()))
    contrib = np.zeros(nc + 1, np.int64); cs_, ce_ = iv[0]
    for a_, b_ in iv[1:]:
        if a_ <= ce_ + 1:
            ce_ = max(ce_, b_)
        else:
            contrib[cs_] += 1; contrib[ce_ + 1] -= 1; cs_, ce_ = a_, b_
    contrib[cs_] += 1; contrib[ce_ + 1] -= 1; contrib = np.cumsum(contrib)[:nc]
    selfveto_walk += int((contrib[r] != 1).sum())
log('UNITTEST self-veto: global visit>span nodes', selfveto_global, '| 20-walk own-contribution != 1 at visited ranks', selfveto_walk)
assert selfveto_global == 0 and selfveto_walk == 0, 'self-veto unit test failed'
with open(outp + '.walkdiag.tsv', 'w') as f_:
    f_.write('walk\thap\tsteps\tbp\tcand_visited\tintact_pieces\tmonotone\n')
    for i_, row in enumerate(wdiag):
        f_.write(str(i_) + '\t' + '\t'.join(str(x) for x in row) + '\n')
def anchor_pairs(wi_, anc, ar_):
    """positions (in walk steps) of anchors, their ranks, and indices of consecutive pairs in the same intact piece."""
    _, n, _ = W[wi_]; cp, piece = WP[wi_]
    m = anc[n[cp]]; pos = cp[m]; pc = piece[m]; ar = ar_[n[pos]]
    if len(pos) < 2:
        return pos, ar, np.zeros(0, np.int64), pc
    return pos, ar, np.flatnonzero(pc[1:] == pc[:-1]), pc
def frame_cov(anc):
    ar_ = np.full(N, -1, np.int64); A_ = np.flatnonzero(anc)[np.argsort(topo[anc])]; ar_[A_] = np.arange(len(A_))
    cov = np.zeros(H); tot = np.zeros(H)
    for wi_, (h_, n, _) in enumerate(W):
        tot[h_] += nlen[n].sum()
        pos, ar, same, _ = anchor_pairs(wi_, anc, ar_)
        if len(same) == 0:
            continue
        cs = np.concatenate([[0], np.cumsum(nlen[n])]); cov[h_] += (cs[pos[same + 1]] - cs[pos[same]]).sum()
    f = cov / np.maximum(tot, 1)
    return len(A_), {'min': float(f.min()), 'median': float(np.median(f)), 'max': float(f.max())}
fstats = {}
for F in (1.0, 0.99, 0.95):
    m = np.zeros(N, bool); ok = (span > 0) & (visit >= F * span); m[rank_nodes[ok]] = True
    na, fc = frame_cov(m); fstats[str(F)] = {'anchors': na, 'frame_cov': fc}
    log('F', F, 'anchors', na, 'frame coverage', fc)
anchor = np.zeros(N, bool); ok = (span > 0) & (visit >= F_USE * span); anchor[rank_nodes[ok]] = True
# supported skips (deletions shared by >= SUP intact walks) merge the skipped anchors into one block
for it_ in range(5):
    A = np.flatnonzero(anchor)[np.argsort(topo[anchor])]; arank = np.full(N, -1, np.int64); arank[A] = np.arange(len(A))
    skips = []
    for wi_ in range(len(W)):
        pos, ar, same, _ = anchor_pairs(wi_, anchor, arank)
        j = same[ar[same + 1] - ar[same] > 1]
        if len(j):
            skips.append(np.stack([np.full(len(j), W[wi_][0]), ar[j], ar[j + 1]], 1))
    if not skips:
        break
    hk = np.unique(np.concatenate(skips), axis=0)              # (haplotype, a, b) once per haplotype (Vesper caveat)
    sk, sc = np.unique(hk[:, 1:], axis=0, return_counts=True); sk = sk[sc >= SUP]   # >= 2 distinct haplotypes
    demote = np.zeros(len(A), bool)
    for a, b in sk.tolist():
        demote[a + 1:b] = True
    log('skip merge iter', it_, 'supported skips', len(sk), 'anchors demoted', int(demote.sum()))
    if not demote.any():
        break
    anchor[A[demote]] = False
bad = cand & ~anchor; comp_bad_n = len(comp_bad)
A = np.flatnonzero(anchor)[np.argsort(topo[anchor])]; arank = np.full(N, -1, np.int64); arank[A] = np.arange(len(A))
na_, fc_ = frame_cov(anchor); fstats['final'] = {'anchors': na_, 'frame_cov': fc_}; log('final anchors', na_, 'frame coverage', fc_)
# reach distribution at final anchors (Vesper caveat 3): reaching long walks per anchor; >=50%-of-haplotypes = sensitivity only
reach_at = span[rank[A]] if len(A) else np.zeros(0, np.int64)
fstats['reach_per_anchor'] = {'quantiles_0_10_50_90_100': [float(x) for x in np.percentile(reach_at, [0, 10, 50, 90, 100])] if len(A) else [],
                              'n_long_walks': nlong, 'n_haplotypes': H,
                              'anchors_reach_ge_half_haps': int((reach_at >= H / 2).sum())}
m50 = anchor.copy(); m50[A[reach_at < H / 2]] = False
na5, fc5 = frame_cov(m50); fstats['sensitivity_reach_ge_half'] = {'anchors': na5, 'frame_cov': fc5}
log('reach per anchor', fstats['reach_per_anchor'], '| sensitivity reach>=50% haps', na5, fc5)

if _os_.environ.get('WREF_DIAG_ONLY'):
    import csv as _csv
    D = {'chrom': chrom}
    # (1) five-class bp decomposition per walk (final anchors); must sum exactly to walk bp
    CL = ['i_no_anchor', 'ii_outside_first_last', 'iii_diff_piece', 'iv_same_piece_skip', 'v_same_piece_consecutive']
    tot_cls = np.zeros(5, np.int64); gaps = []   # (walk, class, bp)
    per_walk_cls = []
    for wi_, (h_, n, _) in enumerate(W):
        cs = np.concatenate([[0], np.cumsum(nlen[n])]); L = int(cs[-1]); c5 = np.zeros(5, np.int64)
        pos, ar, same, pc = anchor_pairs(wi_, anchor, arank)
        if len(pos) == 0:
            c5[0] = L; gaps.append((wi_, 0, L))
        else:
            pre = int(cs[pos[0]]); post = L - int(cs[pos[-1]])          # last anchor's own bp counted in 'after'
            c5[1] = pre + post
            if pre: gaps.append((wi_, 1, pre))
            if post: gaps.append((wi_, 1, post))
            if len(pos) > 1:
                seg = cs[pos[1:]] - cs[pos[:-1]]
                diffp = pc[1:] != pc[:-1]; step = ar[1:] - ar[:-1]
                k3 = diffp; k4 = (~diffp) & (step > 1); k5 = (~diffp) & (step == 1)
                c5[2] = seg[k3].sum(); c5[3] = seg[k4].sum(); c5[4] = seg[k5].sum()
                for cl_, m_ in ((2, k3), (3, k4)):
                    gaps += [(wi_, cl_, int(x)) for x in seg[m_]]
                assert (k3 | k4 | k5).all(), 'unclassified segment'
        assert c5.sum() == L, ('class sum mismatch', wi_, c5.sum(), L)
        tot_cls += c5; per_walk_cls.append((haps[h_], L, *c5.tolist()))
    D['class_bp_total'] = dict(zip(CL, tot_cls.tolist())); D['class_frac_total'] = dict(zip(CL, (tot_cls / tot_cls.sum()).tolist()))
    D['frame_cov_check_iv_plus_v'] = float((tot_cls[3] + tot_cls[4]) / tot_cls.sum())
    log('5-class bp fractions', D['class_frac_total'])
    with open(outp + '.walkclasses.tsv', 'w') as f_:
        f_.write('hap\tbp\t' + '\t'.join(CL) + '\n')
        for r_ in per_walk_cls:
            f_.write('\t'.join(map(str, r_)) + '\n')
    # (2) bp-weighted gap lengths (lost classes i-iv) and share of lost bp in the 10 largest gaps
    g = np.array([x[2] for x in gaps], np.int64); gc = np.array([x[1] for x in gaps])
    if len(g):
        o = np.argsort(g); cw = np.cumsum(g[o]) / g.sum()
        D['gap_bp_weighted_quantiles_10_50_90_99'] = [int(g[o][np.searchsorted(cw, q)]) for q in (0.1, 0.5, 0.9, 0.99)]
        D['gap_count_by_class'] = {CL[k]: int((gc == k).sum()) for k in range(4)}
        D['gap_bp_by_class'] = {CL[k]: int(g[gc == k].sum()) for k in range(4)}
        D['lost_bp_top10_gaps_frac_of_lost'] = float(np.sort(g)[-10:].sum() / g.sum())
        per_w = {}
        for wi_, cl_, b_ in gaps:
            per_w.setdefault(wi_, []).append(b_)
        fr = [sum(sorted(v)[-10:]) / sum(v) for v in per_w.values() if sum(v) > 0]
        D['per_walk_top10_gap_share_median'] = float(np.median(fr)) if fr else None
    log('gaps', {k: D.get(k) for k in ('gap_bp_weighted_quantiles_10_50_90_99', 'lost_bp_top10_gaps_frac_of_lost', 'per_walk_top10_gap_share_median')})
    # (3) position map: one long walk per superpop (longest), 1-Mb windows along the walk; CHM13 annotation via the CHM13 walk
    SUPER = {}
    for sp_, pops in {'AFR': 'YRI LWK GWD MSL ESN ASW ACB ASL MKK', 'AMR': 'MXL PUR CLM PEL', 'EAS': 'CHB JPT CHS CDX KHV',
                      'EUR': 'CEU TSI FIN GBR IBS', 'SAS': 'GIH PJL BEB STU ITU'}.items():
        for p_ in pops.split():
            SUPER[p_] = sp_
    md = {r['sample_id']: SUPER.get(r['population_abbreviation'], 'OTH') for r in _csv.DictReader(open(_os_.environ['WREF_META'], encoding='utf-8', errors='replace'))}
    chmpos = np.full(N, -1, np.int64)
    if chm_walks:
        cn = idx(np.concatenate(chm_walks)); ccs = np.concatenate([[0], np.cumsum(nlen[cn])])[:-1]
        first = np.unique(cn, return_index=True); chmpos[first[0]] = ccs[first[1]]
    ann = {'censat': [], 'ct': [], 'sd': []}
    for name_, f_ in (('censat', _os_.environ.get('WREF_CENSAT')), ('sd', _os_.environ.get('WREF_SD'))):
        if f_:
            for l in open(f_):
                x = l.split('\t')
                if x[0] != chrom:
                    continue
                key = 'ct' if (name_ == 'censat' and x[3].startswith('ct_')) else name_
                ann[key].append((int(x[1]), int(x[2])))
    def ann_frac(cpos, bps, iv):
        if not iv or not len(cpos):
            return 0.0
        iv = np.array(sorted(iv)); i_ = np.searchsorted(iv[:, 0], cpos, side='right') - 1
        hit = (i_ >= 0) & (cpos < iv[np.maximum(i_, 0), 1]); return float(bps[hit].sum() / max(bps.sum(), 1))
    pick = {}
    for wi_, (h_, n, _) in enumerate(W):
        sp_ = md.get(haps[h_].split('#')[0], 'OTH'); L = int(nlen[n].sum())
        if sp_ != 'OTH' and (sp_ not in pick or L > pick[sp_][1]):
            pick[sp_] = (wi_, L)
    pm = []
    for sp_, (wi_, L) in sorted(pick.items()):
        h_, n, _ = W[wi_]; cs = np.concatenate([[0], np.cumsum(nlen[n])])
        cls = np.zeros(len(n), np.int64)              # class per step
        pos, ar, same, pc = anchor_pairs(wi_, anchor, arank)
        if len(pos) == 0:
            cls[:] = 0
        else:
            cls[:pos[0]] = 1; cls[pos[-1]:] = 1
            for k_ in range(len(pos) - 1):
                a_, b_ = pos[k_], pos[k_ + 1]
                cls[a_:b_] = 2 if pc[k_ + 1] != pc[k_] else (3 if ar[k_ + 1] - ar[k_] > 1 else 4)
        win = (cs[:-1] // 1_000_000).astype(np.int64); cp_ = chmpos[n]; bps = nlen[n]
        for w_ in range(int(win.max()) + 1):
            m_ = win == w_; b_ = bps[m_]; tot = int(b_.sum())
            row = {'superpop': sp_, 'hap': haps[h_], 'window_Mb': w_, 'bp': tot}
            for k_ in range(5):
                row[CL[k_]] = float(b_[cls[m_] == k_].sum() / max(tot, 1))
            mm = cp_[m_] >= 0
            row['chm13_mapped_frac'] = float(b_[mm].sum() / max(tot, 1))
            row['chm13_median_Mb'] = float(np.median(cp_[m_][mm]) / 1e6) if mm.any() else None
            for key in ('censat', 'ct', 'sd'):
                row[key + '_frac'] = ann_frac(cp_[m_][mm], b_[mm], ann[key])
            pm.append(row)
    with open(outp + '.posmap.tsv', 'w') as f_:
        keys = list(pm[0].keys()); f_.write('\t'.join(keys) + '\n')
        for r_ in pm:
            f_.write('\t'.join(str(r_[k]) for k in keys) + '\n')
    D['posmap_walks'] = {sp_: haps[W[wi_][0]] for sp_, (wi_, L) in pick.items()}
    # loss attribution over the picked walks: lost bp (classes i-iv) inside censat / ct / SD / unmapped vs elsewhere
    att = {'censat': 0.0, 'ct': 0.0, 'sd': 0.0, 'chm13_unmapped': 0.0, 'lost_total': 0.0}
    for r_ in pm:
        lost = r_['bp'] * (1 - r_[CL[4]]); att['lost_total'] += lost
        for key in ('censat', 'ct', 'sd'):
            att[key] += lost * r_[key + '_frac']
        att['chm13_unmapped'] += lost * (1 - r_['chm13_mapped_frac'])
    D['lost_bp_attribution_picked_walks_approx'] = att
    log('loss attribution (approx, window-level)', att)
    # (4) tie-order test: a second legal linear extension (reverse ready-order ties), same candidates/thresholds
    indeg2 = indeg0.copy(); topo2 = np.full(N, -1, np.int64); q2 = [int(v) for v in np.flatnonzero(cand & (indeg2 == 0))][::-1]; k2 = 0
    while q2:
        v = q2.pop(); topo2[v] = k2; k2 += 1
        for w in reversed(adj.get(v, [])):
            indeg2[w] -= 1
            if indeg2[w] == 0:
                q2.append(w)
    def reach_and_anchors(topo_):
        rn = np.flatnonzero(cand)[np.argsort(topo_[cand])]; rk = np.full(N, -1, np.int64); rk[rn] = np.arange(len(rn))
        WP_ = []; sp_ = np.zeros(len(rn) + 1, np.int64); vi_ = np.zeros(len(rn), np.int64); jump = 0
        for _, n, _ in W:
            cp = np.flatnonzero(cand[n]); c = n[cp]
            ok_ = np.isin(c[:-1] * N + c[1:], SUPARR) & (rk[c[1:]] > rk[c[:-1]]) if len(c) > 1 else np.zeros(0, bool)
            piece = np.concatenate([[0], np.cumsum(~ok_)]) if len(c) > 1 else np.zeros(len(c), np.int64); WP_.append((cp, piece))
            if nlen[n].sum() < MINW or len(c) == 0:
                continue
            r = rk[c]; vi_[r] += 1; st_ = np.concatenate([[0], np.flatnonzero(np.diff(piece)) + 1])
            iv = sorted(zip(np.minimum.reduceat(r, st_).tolist(), np.maximum.reduceat(r, st_).tolist())); u = 0
            cs_, ce_ = iv[0]
            for a_, b_ in iv[1:]:
                if a_ <= ce_ + 1:
                    ce_ = max(ce_, b_)
                else:
                    sp_[cs_] += 1; sp_[ce_ + 1] -= 1; u += ce_ - cs_ + 1; cs_, ce_ = a_, b_
            sp_[cs_] += 1; sp_[ce_ + 1] -= 1; u += ce_ - cs_ + 1
            if u > 0 and (u - len(np.unique(r))) / u > 0.5:
                jump += 1
        sp_ = np.cumsum(sp_)[:len(rn)]; m = np.zeros(N, bool); okk = (sp_ > 0) & (vi_ >= F_USE * sp_); m[rn[okk]] = True
        return m, WP_, jump
    res_ = {}
    global_WP, global_topo = WP, topo
    for nm_, tp_ in ((() if _os_.environ.get('WREF_SKIP_TIEORDER') else (('order_A_used', topo), ('order_B_reversed_ties', topo2)))):
        m, WP_, jump = reach_and_anchors(tp_)
        WP, topo = WP_, tp_
        na, fc = frame_cov(m)
        WP, topo = global_WP, global_topo
        res_[nm_] = {'anchors_95_before_merge': na, 'frame_cov': fc, 'long_walks_reach_mostly_unvisited_gt50pct': jump}
        log('tie-order', nm_, res_[nm_])
    D['tie_order_test'] = res_
    D['F_sweep'] = fstats; D['nlong'] = nlong
    json.dump(D, open(outp + '.diag.json', 'w'), indent=1)
    log('DIAG_DONE'); sys.exit(0)

log('universal anchors', len(A))
# blocks per walk
nblk = len(A) - 1
varblk = np.zeros(max(nblk, 1), bool)
for wi_ in range(len(W)):
    pos, ar, same, _ = anchor_pairs(wi_, anchor, arank)
    consec = same[ar[same + 1] - ar[same] == 1]
    if len(consec) == 0:
        continue
    nz = (pos[consec + 1] - pos[consec] - 1) > 0
    varblk[ar[consec][nz]] = True
nspan = np.zeros(max(nblk, 1), np.int64)
for wi_ in range(len(W)):
    pos, ar, same, _ = anchor_pairs(wi_, anchor, arank)
    consec = same[ar[same + 1] - ar[same] == 1]
    np.add.at(nspan, ar[consec], 1)
log('blocks', nblk, 'with any non-empty allele', int(varblk.sum()), 'spanned by nobody', int((nspan[:nblk] == 0).sum()))
rng = np.random.default_rng(20261214)
R1 = rng.integers(1, 2 ** 63, size=(N, 2), dtype=np.uint64); R2 = rng.integers(1, 2 ** 63, size=(N, 2), dtype=np.uint64)
from panelkey import prefix as _pk_prefix, slice_keys as _pk_keys   # order-sensitive allele keys (Vesper bgajcexr)
B1_ = np.uint64(0x9E3779B97F4A7C15); B2_ = np.uint64(0xC2B2AE3D27D4EB4F)
rows_b, rows_h, rows_k1, rows_k2, rows_w, rows_s, rows_e = [], [], [], [], [], [], []
cov_bp = np.zeros(H); tot_bp = np.zeros(H)
for wi, (h, n, rev) in enumerate(W):
    tot_bp[h] += nlen[n].sum()
    pos, ar, same, _ = anchor_pairs(wi, anchor, arank)
    if len(same) == 0:
        continue
    cs_ = np.concatenate([[0], np.cumsum(nlen[n])])
    cov_bp[h] += (cs_[pos[same + 1]] - cs_[pos[same]]).sum()
    consec = same[ar[same + 1] - ar[same] == 1]     # blocks fully contained in an intact piece of this walk
    consec = consec[varblk[ar[consec]]]             # observations kept only for blocks that vary in length
    o = rev.astype(np.int64)
    H1, P1 = _pk_prefix(n, o, R1, B1_); H2, P2 = _pk_prefix(n, o, R2, B2_)
    s = pos[consec] + 1; e = pos[consec + 1]           # steps s..e-1 between the anchors
    rows_b.append(ar[consec]); rows_h.append(np.full(len(consec), h)); rows_w.append(np.full(len(consec), wi))
    rows_k1.append((_pk_keys(H1, P1, s, e) ^ (e - s).astype(np.uint64)).view(np.int64)); rows_k2.append(_pk_keys(H2, P2, s, e).view(np.int64)); rows_s.append(s); rows_e.append(e)
B = np.concatenate(rows_b); Hh = np.concatenate(rows_h); K1 = np.concatenate(rows_k1); K2 = np.concatenate(rows_k2)
Wi = np.concatenate(rows_w); S = np.concatenate(rows_s); Ee = np.concatenate(rows_e)
log('block observations', len(B))
o = np.lexsort((K2, K1, B)); B, Hh, K1, K2, Wi, S, Ee = B[o], Hh[o], K1[o], K2[o], Wi[o], S[o], Ee[o]
newal = np.ones(len(B), bool); newal[1:] = (B[1:] != B[:-1]) | (K1[1:] != K1[:-1]) | (K2[1:] != K2[:-1])
alid = np.cumsum(newal) - 1
nal = np.bincount(B[newal], minlength=nblk)
RC = bytes.maketrans(b'ACGTNacgtn', b'TGCANtgcan')
def spell(wi, s, e):
    _, n, rev = W[wi]
    return b''.join(seqs[x][::-1].translate(RC) if r else seqs[x] for x, r in zip(n[s:e].tolist(), rev[s:e].tolist()))
first = np.flatnonzero(newal)
alseq = [spell(Wi[i], S[i], Ee[i]) for i in first]
# samples (HPRC) and GT
samples = sorted({h.split('#')[0] for h in haps})
hcol = {}
for h in haps:
    s_, k_ = h.split('#'); hcol[hidx[h]] = (samples.index(s_), int(k_) - 1)
var = nal >= 2
recs = np.flatnonzero(var)
# allele order within block: by sequence (AMENDMENT_8 tie rule independent of any reference)
blk_first = {}
for j, i in enumerate(first):
    blk_first.setdefault(int(B[i]), []).append(j)
local = np.zeros(len(first), np.int64); block_alleles = {}
for b_, js in blk_first.items():
    js_sorted = sorted(js, key=lambda j: alseq[j])
    for r_, j in enumerate(js_sorted):
        local[j] = r_
    block_alleles[b_] = [alseq[j] for j in js_sorted]
loc = local[alid]
recs_all = np.flatnonzero(var); rpos = np.full(nblk, -1, np.int64); rpos[recs_all] = np.arange(len(recs_all))
hs = np.array([hcol[i][0] for i in range(H)]); hk = np.array([hcol[i][1] for i in range(H)])
gt = np.full((len(recs_all), len(samples), 2), -1, np.int16)
m_ = rpos[B] >= 0
gt[rpos[B[m_]], hs[Hh[m_]], hk[Hh[m_]]] = loc[m_]
# skeleton: anchors + invariant blocks between records
def aseq_(x):
    return seqs[x][::-1].translate(RC) if anc_rev[x] else seqs[x]
skel = []; cur = [aseq_(A[0])]
rec_set = set(recs.tolist())
for b_ in range(nblk):
    if b_ in rec_set:
        skel.append(b''.join(cur)); cur = []
    else:
        if varblk[b_]:
            al = block_alleles.get(b_, [None])
            cur.append(al[0] if al[0] is not None else b'N' * 100)
        elif nspan[b_] == 0:
            cur.append(b'N' * 100)                     # block nobody spans: unresolved gap marker (not a deletion)
    cur.append(aseq_(A[b_ + 1]))
skel.append(b''.join(cur))
# orientation of anchors themselves: all forward by construction? anchors visited in one orientation; use it
p_ = 1
with open(outp + '.records.tsv', 'w') as f:
    for i_, b_ in enumerate(recs.tolist()):
        al = [a.decode() for a in block_alleles[b_]]; p_ += len(skel[i_])
        g = ['|'.join('.' if x < 0 else str(x) for x in gt[rpos[b_], s_]) for s_ in range(len(samples))]
        f.write(f'{chrom}\t{p_}\t{al[0]}\t{",".join(al[1:]) if len(al) > 1 else "."}\t' + '\t'.join(g) + '\n')
        p_ += len(al[0])
open(outp + '.samples.txt', 'w').write(''.join(s + '\n' for s in samples))
sk = np.frombuffer(b''.join(skel), dtype=np.uint8); skoff = np.concatenate([[0], np.cumsum([len(x) for x in skel])])
np.savez(outp + '.skel.npz', seq=sk, off=skoff, rec_block=recs)
stats = {'chrom': chrom, 'nodes': int(N), 'hprc_walks': len(W), 'haplotypes': H, 'candidates': int(cand.sum() + len(comp_bad)),
         'dropped_cycles': len(comp_bad), 'support_min': SUP, 'unittest_selfveto': [selfveto_global, selfveto_walk], 'dropped_not_anchor': int(bad.sum()), 'anchor_F': F_USE, 'min_walk_bp': MINW, 'long_walks': nlong, 'F_sweep': fstats, 'anchors': int(len(A)),
         'blocks': int(nblk), 'variable_blocks': int(len(recs)), 'blocks_nobody_spans': int((nspan[:nblk] == 0).sum()),
         'skeleton_bp': int(len(sk)), 'anchor_bp': int(nlen[A].sum()),
         'hap_frame_coverage_frac': {'min': float((cov_bp / np.maximum(tot_bp, 1)).min()),
                                     'median': float(np.median(cov_bp / np.maximum(tot_bp, 1))),
                                     'max': float((cov_bp / np.maximum(tot_bp, 1)).max())},
         'hap_bp_outside_frame_median': float(np.median(tot_bp - cov_bp)), 'sec': round(time.time() - T0, 1)}
json.dump(stats, open(outp + '.stats.json', 'w'), indent=1)
log('PANEL_OK', json.dumps(stats))
