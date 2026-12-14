# WREF: a weighted median reference from the HPRC pangenome graph

The HPRC Release 2 Minigraph-Cactus graph has nodes (shared stretches of DNA) and paths (real haplotypes). Along a
chromosome it alternates between nodes every haplotype passes through and bubbles where they differ. A linear
reference is one walk through the graph. WREF picks the walk whose sequence is closest, on average, to the training
haplotypes:

    R = argmin over walks W of  sum_j w_j * editdist(seq(W), h_j)

## Weights (sampling-bias adjustment)
K_ij = fraction of bubbles where haplotypes i and j take the same route (uncentered, K_ii = 1). Weights solve
min w'Kw subject to w >= 0, sum w = 1 (no tuning constant). Near-copies from an over-sampled group share weight instead
of multiplying it. `imbalance.py` tests this by down-sampling one superpopulation and refitting.

## Algorithm
Bubbles = top-level snarls of the graph as written by `vg deconstruct` + `vcfbub` (the MC VCF). Because bubbles are
separated by shared nodes, the per-bubble weighted edit loss decomposes and the optimum takes, per bubble, the
training traversal minimizing sum_j w_j ED(a, g_j), with ED the exact edit distance (edlib). Approximations, stated:
per-bubble edit sums bound the full edit distance from above (equal when the optimal alignment maps each shared node
onto itself); candidate traversals are those taken by training haplotypes. `bf.py` checks the per-bubble choice
against brute-force exact weighted edit distance on small regions.

## Kernel
`kernel.solve_bubble(alleles: list[bytes], w, hap_allele) -> (best_index, weighted_cost)` is Vesper's exact kernel,
imported from `vesper_kernel.py` (verbatim from branch vesper/kernel d8842c6); `kernel.cost_matrix` is the WREF loader helper. `kernel_allpairs.py` is the all-pairs
cross-check. The kernel is swappable (hap_allele -1 = missing; ties to smallest index; exact majority shortcut since ED is a metric). `wref3.py`
uses a vectorized equivalent and asserts identical choices on 20000 random bubbles per chromosome.

## Files
- `extract3.py`: VCF -> arrays with exact per-bubble edit-distance matrices (process pool, identical strings collapsed).
- `wref3.py`: wref2 + exact costs, kernel self-check, K PSD check, missingness report, per-stage timing.
- `extract2.py`: VCF (bcftools query) -> per-chromosome arrays (genotypes, per-bubble allele cost matrices).
- `wref2.py`: hold-out split, K, weights, builds (weighted/equal median, per-bubble mode, whole-haplotype medoid),
  diagnostics, held-out edits.
- `bf.py`: exact check. `imbalance.py`: panel-imbalance test. `readout.py`: summaries + bootstrap CIs.
- `mkvcf.py`, `chainlift.py`, `simprep.py`, `simreads.py`, `mapstats2.py`, `aggregate.py`: read-mapping tests
  (consensus references with chains, simulated reads from held-out haplotypes, per-read placement, SD split).

Inputs are public: HPRC R2 MC v2.1 GRCh38 VCF, HPRC sample metadata, 1000 Genomes NYGC CRAMs, UCSC segdups.
Requires python3 + numpy, bcftools, samtools, minimap2.
