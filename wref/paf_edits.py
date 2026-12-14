#!/usr/bin/env python3
"""AMENDMENT_7 metric from minimap2 -c PAF (one query haplotype chromosome vs one reference chromosome).
edits = sum NM over primary alignments (tp:A:P) + query bases not covered by any primary alignment
        + reference bases not covered by any primary alignment.
usage: paf_edits.py PAF QLEN_TOTAL TLEN  -> prints one TSV line: nm q_uncov t_uncov edits q_cov_frac t_cov_frac"""
import sys


def union_len(iv):
    iv.sort(); tot = 0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


paf, qlen, tlen = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
nm = 0; qi = []; ti = []
for line in open(paf):
    f = line.rstrip('\n').split('\t')
    if len(f) < 12:
        continue
    tags = dict((t[:2], t[5:]) for t in f[12:])
    if tags.get('tp') != 'P':
        continue
    nm += int(tags.get('NM', 0))
    qi.append((f[0], int(f[2]), int(f[3]))); ti.append((int(f[7]), int(f[8])))
byq = {}
for q, s, e in qi:
    byq.setdefault(q, []).append((s, e))
qcov = sum(union_len(v) for v in byq.values())
tcov = union_len(ti)
qun = max(qlen - qcov, 0); tun = max(tlen - tcov, 0)
print(f'{nm}\t{qun}\t{tun}\t{nm + qun + tun}\t{qcov / max(qlen, 1):.5f}\t{tcov / max(tlen, 1):.5f}')
