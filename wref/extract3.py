#!/usr/bin/env python3
"""extract2 + EXACT edit-distance cost matrices (edlib, identical strings collapsed) computed in a process pool,
plus allele sequences (aseq/aoff). stdin: bcftools query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n'.
usage: extract3.py SAMPLES.txt OUT.npz NPROC
Arrays: pos rlen nall gt coff cost snp alen aseq aoff hap_names dropped_overlap n_records chrom timing"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
if os.environ.get('WREF_PYLIB'): sys.path.insert(0, os.environ['WREF_PYLIB'])
import numpy as np
from multiprocessing import Pool
from kernel import cost_matrix

BATCH = 2000


def work(lines):
    out = []
    tc = 0.0
    for line in lines:
        f = line.rstrip('\n').split('\t')
        ref = f[2]; alts = f[3].split(',') if f[3] != '.' else []
        alle = [ref] + alts
        row = []
        for g in f[4:]:
            for a in g.replace('/', '|').split('|'):
                row.append(-1 if a == '.' else int(a))
        t_ = time.time(); C = cost_matrix([a.encode() for a in alle]).astype(np.int64); tc += time.time() - t_
        out.append((int(f[1]), len(ref), alle, np.array(row, dtype=np.int16), C.ravel()))
    return out, tc, len(lines)


def main():
    t0 = time.time()
    samples = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    outp = sys.argv[2]; nproc = int(sys.argv[3])
    hap_names = None; last_end = -1; dropped = 0; n = 0; chrom = None
    batches = []; cur = []

    def gen():
        nonlocal hap_names, last_end, dropped, n, chrom, cur
        for line in sys.stdin:
            f = line.split('\t', 4)
            chrom = f[0]; p = int(f[1]); n += 1
            if p <= last_end:
                dropped += 1
                continue
            last_end = p + len(f[2]) - 1
            if hap_names is None:
                gts = line.rstrip('\n').split('\t')[4:]
                hap_names = []
                for s, g in zip(samples, gts):
                    hap_names += [s + '#1', s + '#2'] if ('|' in g or '/' in g) else [s]
            cur.append(line)
            if len(cur) >= BATCH:
                yield cur; cur = []
        if cur:
            yield cur
    pos, rlen, nall, rows, costs, alen, seqs = [], [], [], [], [], [], []
    with Pool(nproc) as P:
        tcost = 0.0
        for res, tc, _n in P.imap(work, gen(), chunksize=1):
            tcost += tc
            for p, rl, alle, row, C in res:
                if len(row) != len(hap_names):
                    sys.exit(f'ploidy changed at {chrom}:{p}')
                pos.append(p); rlen.append(rl); nall.append(len(alle)); rows.append(row); costs.append(C)
                for a in alle:
                    alen.append(len(a)); seqs.append(a.encode())
    nall = np.array(nall, dtype=np.int16)
    coff = np.concatenate([[0], np.cumsum(nall.astype(np.int64) ** 2)])
    aoff = np.concatenate([[0], np.cumsum(alen)]).astype(np.int64)
    snp = np.zeros(len(pos), bool)   # unused under AMENDMENT_1+ (K over all bubbles)
    np.savez(outp, pos=np.array(pos, dtype=np.int64), rlen=np.array(rlen, dtype=np.int32), nall=nall,
             gt=np.vstack(rows), coff=coff, cost=np.concatenate(costs).astype(np.int64), snp=snp,
             alen=np.array(alen, dtype=np.int64), aseq=np.frombuffer(b''.join(seqs), dtype=np.uint8), aoff=aoff,
             hap_names=np.array(hap_names), dropped_overlap=np.array(dropped), n_records=np.array(n),
             chrom=np.array(chrom), timing=np.array(time.time() - t0), timing_cost_matrix_cpu=np.array(tcost))
    print(f'EXTRACT3_OK {chrom} records={n} kept={len(pos)} dropped_overlap={dropped} haps={len(hap_names)} '
          f'sec={time.time() - t0:.0f} cost_matrix_cpu_sec={tcost:.0f}', flush=True)


if __name__ == '__main__':
    main()
