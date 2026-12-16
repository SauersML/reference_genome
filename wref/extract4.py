#!/usr/bin/env python3
"""Records -> per-chromosome arrays with exact edit-distance matrices (edlib NW), parallel over allele pairs.
stdin: bcftools query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n'
Arrays: pos rlen nall gt coff cost snp alen aseq aoff hap_names dropped_overlap n_records chrom timing*
  (gt: -1 = missing; cost: flattened nall x nall matrices at coff; aseq/aoff: allele sequences, REF first)
Phase 1: parse all records (one starting at or before the end of the last kept record is dropped), keep allele strings. Phase 2: every distinct-string pair of
every bubble becomes a task; tasks are cost-balanced into chunks (len_a*len_b estimate) and run on a fork pool that
inherits the strings (no per-task pickling of sequences). Phase 3: assemble per-bubble matrices.
usage: extract4.py SAMPLES.txt OUT.npz NPROC"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('WREF_PYLIB'):
    sys.path.insert(0, os.environ['WREF_PYLIB'])
import numpy as np
import multiprocessing as mp
from kernel import ed

U_ALL = None   # list of distinct allele strings per bubble (bytes), inherited by forked workers


def run_chunk(chunk):
    out = np.empty(len(chunk), dtype=np.int64)
    t = time.time()
    for k, (b, i, j) in enumerate(chunk):
        u = U_ALL[b]
        out[k] = ed(u[i], u[j])
    return chunk, out, time.time() - t


def main():
    global U_ALL
    t0 = time.time()
    samples = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    outp = sys.argv[2]; nproc = int(sys.argv[3])
    hap_names = None; last_end = -1; dropped = 0; n = 0; chrom = None
    pos, rlen, nall, rows, alen, seqs, U, idxmap = [], [], [], [], [], [], [], []
    for line in sys.stdin:
        f = line.rstrip('\n').split('\t')
        chrom = f[0]; p = int(f[1]); n += 1
        if p <= last_end:
            dropped += 1
            continue
        last_end = p + len(f[2]) - 1
        if hap_names is None:
            hap_names = []
            for s in samples:   # always 2 columns per sample (haploid calls -> second column missing)
                hap_names += [s + '#1', s + '#2']
        alle = [f[2]] + (f[3].split(',') if f[3] != '.' else [])
        row = []
        for g in f[4:]:
            parts = g.replace('/', '|').split('|')
            if len(parts) == 1:
                parts = parts + ['.']
            for a in parts:
                row.append(-1 if a == '.' else int(a))
        if len(row) != len(hap_names):
            sys.exit(f'ploidy changed at {chrom}:{p}')
        ab = [a.encode() for a in alle]
        uniq = {}
        idx = [uniq.setdefault(a, len(uniq)) for a in ab]
        pos.append(p); rlen.append(len(f[2])); nall.append(len(alle)); rows.append(np.array(row, dtype=np.int16))
        U.append(list(uniq)); idxmap.append(np.array(idx, dtype=np.int32))
        alen.extend(len(a) for a in ab); seqs.extend(ab)
    t1 = time.time()
    # tasks: all distinct pairs with both strings non-trivial; trivial ones computed inline
    tasks = []; costs_est = []
    D = [np.zeros((len(u), len(u)), dtype=np.int64) for u in U]
    for b, u in enumerate(U):
        m = len(u)
        if m < 2:
            continue
        for i in range(m):
            for j in range(i + 1, m):
                a, c = u[i], u[j]
                if not a or not c or (len(a) <= 1 and len(c) <= 1):
                    D[b][i, j] = D[b][j, i] = ed(a, c)
                else:
                    tasks.append((b, i, j)); costs_est.append(len(a) * len(c))
    U_ALL = U
    t2 = time.time()
    # cost-balanced chunks: big pairs alone, small pairs grouped
    order = np.argsort(-np.array(costs_est, dtype=np.float64)) if tasks else np.array([], dtype=np.int64)
    target = max(sum(costs_est) / (nproc * 50), 1.0) if tasks else 1.0
    chunks = []; cur = []; acc = 0.0
    for k in order:
        cur.append(tasks[k]); acc += costs_est[k]
        if acc >= target or len(cur) >= 20000:
            chunks.append(cur); cur = []; acc = 0.0
    if cur:
        chunks.append(cur)
    cpu = 0.0
    ctx = mp.get_context('fork')
    with ctx.Pool(nproc) as P:
        for chunk, res, dt in P.imap_unordered(run_chunk, chunks, chunksize=1):
            cpu += dt
            for (b, i, j), d in zip(chunk, res):
                D[b][i, j] = D[b][j, i] = d
    t3 = time.time()
    cost = np.concatenate([D[b][np.ix_(idxmap[b], idxmap[b])].ravel() for b in range(len(U))]) if U else np.zeros(0, np.int64)
    nall = np.array(nall, dtype=np.int16)
    coff = np.concatenate([[0], np.cumsum(nall.astype(np.int64) ** 2)])
    aoff = np.concatenate([[0], np.cumsum(alen)]).astype(np.int64)
    np.savez(outp, pos=np.array(pos, dtype=np.int64), rlen=np.array(rlen, dtype=np.int32), nall=nall,
             gt=np.vstack(rows), coff=coff, cost=cost.astype(np.int64), snp=np.zeros(len(pos), bool),
             alen=np.array(alen, dtype=np.int64), aseq=np.frombuffer(b''.join(seqs), dtype=np.uint8), aoff=aoff,
             hap_names=np.array(hap_names), dropped_overlap=np.array(dropped), n_records=np.array(n),
             chrom=np.array(chrom), timing=np.array(time.time() - t0), timing_cost_matrix_cpu=np.array(cpu),
             timing_stages=np.array([t1 - t0, t2 - t1, t3 - t2, time.time() - t3]))
    print(f'EXTRACT4_OK {chrom} records={n} kept={len(pos)} dropped_overlap={dropped} haps={len(hap_names)} '
          f'pairs={len(tasks)} chunks={len(chunks)} parse={t1-t0:.0f}s tasks={t2-t1:.0f}s ed_wall={t3-t2:.0f}s '
          f'ed_cpu={cpu:.0f}s total={time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
