#!/usr/bin/env python3
"""Per-read table from SAM (samtools view -F 0x900, no header) in input order. Mapped positions on chr20/chr22 lifted to
GRCh38 via the reference's chain (none for GRCh38). usage: mapstats2.py CHAIN|- out.npz
Arrays: h (uint64 name hash), r2 (bool read2), mapped, mapq, chr (20/22/0 other/-1 unmapped), pos (GRCh38 1-based for
20/22), mism (NM minus I/D), alnb, tchr/tpos (truth from simulated names HAP:chrom:t1:t2; -1 if none)."""
import sys, re, hashlib
import numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from chainlift import Lift

L = Lift(None if sys.argv[1] == '-' else sys.argv[1])
cig = re.compile(r'(\d+)([MIDNSHP=X])')
cols = {k: [] for k in ('h', 'r2', 'mapped', 'mapq', 'chr', 'pos', 'mism', 'alnb', 'tchr', 'tpos')}
for line in sys.stdin:
    f = line.rstrip('\n').split('\t')
    flag = int(f[1]); nm_ = f[0]
    cols['h'].append(int.from_bytes(hashlib.blake2b(nm_.encode(), digest_size=8).digest(), 'little'))
    r2 = bool(flag & 128); cols['r2'].append(r2)
    p = nm_.split(':')
    if len(p) == 4 and p[1] in ('chr20', 'chr22'):
        cols['tchr'].append(int(p[1][3:])); cols['tpos'].append(int(p[3] if r2 else p[2]))
    else:
        cols['tchr'].append(-1); cols['tpos'].append(-1)
    if flag & 4:
        for k, v in (('mapped', False), ('mapq', 0), ('chr', -1), ('pos', -1), ('mism', 0), ('alnb', 0)):
            cols[k].append(v)
        continue
    cols['mapped'].append(True); cols['mapq'].append(int(f[4]))
    cols['chr'].append(int(f[2][3:]) if f[2] in ('chr20', 'chr22') else 0); cols['pos'].append(int(f[3]))
    m = ind = 0
    for n_, op in cig.findall(f[5]):
        n_ = int(n_)
        if op in 'M=X':
            m += n_
        elif op in 'ID':
            ind += n_
    nm = 0
    for t in f[11:]:
        if t.startswith('NM:i:'):
            nm = int(t[5:]); break
    cols['mism'].append(max(nm - ind, 0)); cols['alnb'].append(m)
A = {k: np.array(v) for k, v in cols.items()}
A['h'] = A['h'].astype(np.uint64)
for c in (20, 22):
    sel = A['chr'] == c
    if sel.any():
        A['pos'][sel] = L.lift(f'chr{c}', A['pos'][sel] - 1) + 1
np.savez_compressed(sys.argv[2], **A)
print('MAPSTATS2_OK', len(A['h']))
