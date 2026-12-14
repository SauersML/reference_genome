#!/usr/bin/env python3
"""Write a VCF of one build's alleles for bcftools consensus.
stdin: `bcftools query -f '%CHROM\t%POS\t%REF\t%ALT\n' -r CHR` of the SAME source VCF used by extract.py.
usage: mkvcf.py builds_CHR.npz BUILD out.vcf
Applies the same overlap rule as extract.py so kept sites line up 1:1 with the npz.
"""
import sys
import numpy as np

z = np.load(sys.argv[1]); b = z[sys.argv[2]]; pos = z['pos']
out = open(sys.argv[3], 'w')
out.write('##fileformat=VCFv4.2\n')
k = 0; last_end = -1; n_alt = 0; chrom = None
for line in sys.stdin:
    c, p, ref, alt = line.rstrip('\n').split('\t')
    p = int(p)
    if p <= last_end:
        continue
    last_end = p + len(ref) - 1
    if chrom is None:
        chrom = c
        out.write(f'##contig=<ID={c}>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n')
    assert pos[k] == p, (k, pos[k], p)
    a = int(b[k]); k += 1
    if a == 0:
        continue
    seq = alt.split(',')[a - 1]
    out.write(f'{c}\t{p}\t.\t{ref}\t{seq}\t.\tPASS\t.\n'); n_alt += 1
assert k == len(pos), (k, len(pos))
print(f'MKVCF_OK {chrom} {sys.argv[2]} sites={k} non_ref={n_alt}')
