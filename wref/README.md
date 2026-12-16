# WREF: a median reference from the HPRC pangenome graph

The HPRC Release 2 Minigraph-Cactus graph has nodes (shared stretches of DNA) and paths (real haplotypes). Along a
chromosome it alternates between nodes every haplotype passes through and bubbles where they differ. A linear
reference is one walk through the graph. WREF picks the walk whose sequence is closest, on average, to the HPRC
haplotypes:

    R = argmin over walks W of  sum_j w_j * editdist(seq(W), h_j)

## Weights: one equal vote per haplotype
Every HPRC haplotype has the same weight, w_j = 1/n (AMENDMENT_9). There is no sampling-bias adjustment: a group with
more haplotypes in the panel has more votes. No haplotypes are held out (AMENDMENT_7), so evaluation uses assemblies
from outside HPRC.

## Algorithm
Bubbles = top-level snarls of the graph as written by `vg deconstruct` + `vcfbub` (the MC VCF). Because bubbles are
separated by shared nodes, the per-bubble edit loss decomposes and the optimum takes, per bubble, the carried
traversal minimizing sum_j w_j ED(a, g_j), with ED the exact edit distance (edlib). Approximations, stated:
per-bubble edit sums bound the full edit distance from above (equal when the optimal alignment maps each shared node
onto itself); candidate traversals are those taken by at least one haplotype. `bf.py` checks the per-bubble choice
against brute-force exact edit distance on small regions.

Ties go to the traversal with the most carriers, then to the smallest sequence. A haplotype with no call at a bubble
does not vote there, and a bubble nobody calls stays uncalled instead of falling back to GRCh38 (AMENDMENT_7).

`panel.py` finds the bubbles from the HPRC walks alone, without the GRCh38-based VCF (AMENDMENT_8, 10 and 11). It
orders anchor nodes along the walks, writes one record per variable block between consecutive anchors, and puts the
sequence between records in a skeleton file. In its records allele 0 is the smallest sequence, not GRCh38, so the
`*_vs_grch38` and `*_nonref` diagnostics of `wrefgw2.py` do not apply to panel builds. The POS column is the block
number, not a base position, so the overlap rule in `extract*.py` wrongly drops blocks that follow a long allele 0:
check that `dropped_overlap` is 0.

## Kernel
`vesper_kernel.solve_bubble(alleles: list[bytes], w, hap_allele) -> (best_index, weighted_cost)` picks the allele of one
bubble exactly (hap_allele -1 = missing). `vesper_neutral.solve_neutral` adds the tie rule above. `wrefgw2.py` uses a
vectorized equivalent and stops if its choices on 20000 random bubbles per chromosome differ from these, or from the
plain all-pairs version in `kernel_allpairs.py`.

## Files
- `panel.py`, `panelkey.py`: graph walks -> panel records, skeleton and stats. `WREF_DIAG_ONLY=1` (needs
  `WREF_META`) writes diagnostics only.
- `extract4.py`: records -> arrays with exact per-bubble edit-distance matrices, parallel over allele pairs.
- `wrefgw2.py`: arrays -> builds: the median, the per-bubble mode and the best single haplotype.
- `mkvcf2.py`: one build as a VCF for `bcftools consensus`. `paf_edits.py`, `evalreadout.py`: edits against assemblies
  from outside HPRC, and their summary.
- `bf.py`: the exact check described above.

The earlier pilot, with weighted and held-out haplotypes and read-mapping tests, is in the history at commit 501e2f2.

Inputs are public: HPRC R2 MC v2.1 GRCh38 VCF, HPRC sample metadata.
Requires python3 + numpy + edlib, vg, bcftools, samtools, minimap2.
