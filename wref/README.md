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

Set `WREF_EQUAL_VOTE=1` when running `wrefgw2.py`. Without it the script still computes the earlier weights (similarity
matrix K, then min w'Kw on the simplex). `imbalance.py` tests those earlier weights.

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
`kernel.solve_bubble(alleles: list[bytes], w, hap_allele) -> (best_index, weighted_cost)` is Vesper's exact kernel,
imported from `vesper_kernel.py` (verbatim from branch vesper/kernel d8842c6); `kernel.cost_matrix` is the WREF loader helper. `kernel_allpairs.py` is the all-pairs
cross-check. The kernel is swappable (hap_allele -1 = missing; ties to smallest index; exact majority shortcut since ED is a metric). `wref3.py`
uses a vectorized equivalent and asserts identical choices on 20000 random bubbles per chromosome.

## Files
- `panel.py`, `panelkey.py`: graph walks -> panel records, skeleton and stats. `WREF_DIAG_ONLY=1` (needs
  `WREF_META`) writes diagnostics only.
- `extract4.py`: records -> arrays with exact per-bubble edit-distance matrices, parallel over allele pairs.
- `wrefgw2.py`: current build script (equal vote, neutral ties, missing stays missing). `wrefgw.py` is its predecessor.
- `mkvcf2.py`: one build as a VCF for `bcftools consensus`. `paf_edits.py`, `evalreadout.py`: edits against assemblies
  from outside HPRC, and their summary.

Earlier pilot (weighted, with held-out haplotypes):
- `extract3.py`: VCF -> arrays with exact per-bubble edit-distance matrices (process pool, identical strings collapsed).
- `wref3.py`: wref2 + exact costs, kernel self-check, K PSD check, missingness report, per-stage timing.
- `extract2.py`: VCF (bcftools query) -> per-chromosome arrays (genotypes, per-bubble allele cost matrices).
- `wref2.py`: hold-out split, K, weights, builds (weighted/equal median, per-bubble mode, whole-haplotype medoid),
  diagnostics, held-out edits.
- `bf.py`: exact check. `imbalance.py`: panel-imbalance test. `readout.py`: summaries + bootstrap CIs.
- `mkvcf.py`, `chainlift.py`, `simprep.py`, `simreads.py`, `mapstats2.py`, `aggregate.py`: read-mapping tests
  (consensus references with chains, simulated reads from held-out haplotypes, per-read placement, SD split).

Inputs are public: HPRC R2 MC v2.1 GRCh38 VCF, HPRC sample metadata, 1000 Genomes NYGC CRAMs, UCSC segdups.
Requires python3 + numpy + edlib, vg, bcftools, samtools, minimap2.
