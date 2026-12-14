#!/usr/bin/env python3
"""Read `bcftools query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n'` on stdin (+ sample list file), write one npz per chromosome.

Output arrays (extract2 = extract + alen: allele lengths flattened in site order, REF first):
  pos (int64, 1-based), rlen (int32, len REF), nall (int16), gt (int16 sites x haps; -1 = missing),
  coff (int64 offsets into cost), cost (int32 flattened nall x nall matrices, affix-trim edit bound),
  snp (bool: biallelic SNP), hap_names (str), dropped_overlap (int)
Haplotype columns: for each diploid sample S -> S#1, S#2; CHM13 -> CHM13 (haploid).
Overlap rule (PLAN): a record whose POS <= end of the last kept record is dropped and counted.
"""
import sys, os
import numpy as np

def trim_cost(a, b):
    if a == b:
        return 0
    p = len(os.path.commonprefix([a, b]))
    a2, b2 = a[p:], b[p:]
    s = len(os.path.commonprefix([a2[::-1], b2[::-1]]))
    return max(len(a2) - s, len(b2) - s)

def main():
    samples_file, out = sys.argv[1], sys.argv[2]
    samples = [l.strip() for l in open(samples_file) if l.strip()]
    pos, rlen, nall, coff, cost, snp, rows, alen = [], [], [], [], [], [], [], []
    hap_names = None
    last_end = -1
    dropped = 0
    n = 0
    off = 0
    chrom = None
    for line in sys.stdin:
        f = line.rstrip('\n').split('\t')
        chrom = f[0]
        p = int(f[1]); ref = f[2]
        alts = f[3].split(',') if f[3] != '.' else []
        n += 1
        if p <= last_end:
            dropped += 1
            continue
        last_end = p + len(ref) - 1
        gts = f[4:]
        if hap_names is None:
            hap_names = []
            for s, g in zip(samples, gts):
                if ('|' in g) or ('/' in g):
                    hap_names += [s + '#1', s + '#2']
                else:
                    hap_names.append(s)
        row = []
        for g in gts:
            parts = g.replace('/', '|').split('|')
            for a in parts:
                row.append(-1 if a == '.' else int(a))
        if len(row) != len(hap_names):
            sys.exit(f'ploidy changed at {chrom}:{p} ({len(row)} vs {len(hap_names)})')
        alle = [ref] + alts
        A = len(alle)
        m = np.zeros((A, A), dtype=np.int32)
        for i in range(A):
            for j in range(i + 1, A):
                c = trim_cost(alle[i], alle[j])
                m[i, j] = m[j, i] = c
        pos.append(p); rlen.append(len(ref)); nall.append(A); alen.extend(len(x) for x in alle)
        coff.append(off); cost.append(m.ravel()); off += A * A
        snp.append(A == 2 and len(ref) == 1 and len(alts[0]) == 1)
        rows.append(np.array(row, dtype=np.int16))
    gt = np.vstack(rows)
    np.savez(out, pos=np.array(pos, dtype=np.int64), rlen=np.array(rlen, dtype=np.int32),
             nall=np.array(nall, dtype=np.int16), gt=gt, coff=np.array(coff + [off], dtype=np.int64),
             cost=np.concatenate(cost), snp=np.array(snp), alen=np.array(alen, dtype=np.int64), hap_names=np.array(hap_names),
             dropped_overlap=np.array(dropped), n_records=np.array(n), chrom=np.array(chrom))
    print(f'EXTRACT_OK {chrom} records={n} kept={len(pos)} dropped_overlap={dropped} haps={len(hap_names)}')

if __name__ == '__main__':
    main()
