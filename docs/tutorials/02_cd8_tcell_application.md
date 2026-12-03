<!-- Built by tools/run_tutorial.py from 02_cd8_tcell_application.src.md: every output block below was printed by that run. Edit the source, not this file. -->

# Tutorial 2 — Chromatin states in CD8 T cells, with replicates

In this tutorial we analyse CUT&RUN data from mouse CD8 T cells in three states:
naive (TN), memory (TMEM) and exhausted (TEX). Each was profiled for four histone marks
in four or eight mice. We will:

1. download the data and describe the samples;
2. choose the number of chromatin states with `chromstate selectk`;
3. fit the states, score every gene and test the differences between conditions with
   `chromstate run`;
4. read the results: which states exist, how they change, and which promoters change
   more than the replicates do.

[Tutorial 3](https://helenhuangmath.github.io/ChromState/docs/tutorial_expression.html)
continues from here and links the states to gene expression.

**The data.** Huang, Baxter *et al.*, *Scientific Reports* 15, 17359 (2025), GEO
[GSE285245](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE285245). P14 CD8 T
cells, naive or 30 days after infection with LCMV Armstrong (memory) or clone 13
(exhausted). Marks: H3K4me3 and H3K27ac (active promoters and enhancers), H3K27me3
(Polycomb repression), H3K9me3 (heterochromatin). Genome mm10.

**Time and size.** The downloads are 12 GB. To keep the run short we analyse one
chromosome, chr11, which carries several genes that define these cell states (*Tcf7*,
*Ccr7*, *Tbx21*, *Havcr2*). Choosing the number of states took between 35 and 100
minutes on our cluster, depending on the node, and `chromstate run` between 25 and 65;
both spend most of their time on a single core. Step 3 can be skipped. Remove
`--chroms chr11` to analyse the whole genome.

## Setup

```bash
pip install "chromstate[all] @ git+https://github.com/helenhuangmath/ChromState.git"
```

```bash
chromstate --version
```

```text
1.1.0
```

## 1. Download the data

GEO has a coverage track (bigWig) for every sample. The table
[`cd8_replicate_bigwigs.tsv`](https://github.com/helenhuangmath/ChromState/blob/main/docs/tutorials/data/cd8_replicate_bigwigs.tsv)
lists the 64 tracks we use: 16 samples × 4 marks, with the name we give each sample and
the GEO address of the file.

```bash
wget -q -nc https://raw.githubusercontent.com/helenhuangmath/ChromState/main/docs/tutorials/data/cd8_replicate_bigwigs.tsv
head -5 cd8_replicate_bigwigs.tsv | cut -f1-3
```

```text
sample	mark	file
TN_d30_r1	H3K4me3	bigwig/GSM8699095_Naive_P14_Day30_H3K4me3_Rep1_S1.scale.bw
TN_d30_r1	H3K27ac	bigwig/GSM8699079_Naive_P14_Day30_H3K27ac_Rep1_S1.scale.bw
TN_d30_r1	H3K27me3	bigwig/GSM8699114_Naive_P14_Day30_H3K27me3_Rep1_S5.scale.bw
TN_d30_r1	H3K9me3	bigwig/GSM8699127_Naive_P14_Day30_H3K9me3_Rep1_S1.scale.bw
```

Download the tracks, the chromosome sizes, the gene annotation and the ENCODE blacklist
of mm10 (regions with artefactual signal in every experiment):

```bash
mkdir -p bigwig
tail -n +2 cd8_replicate_bigwigs.tsv | cut -f4 | wget -q -nc -P bigwig -i -
ls bigwig | wc -l
wget -q -nc https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes
wget -q -nc https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz
wget -q -nc https://github.com/Boyle-Lab/Blacklist/raw/master/lists/mm10-blacklist.v2.bed.gz
ls -lh mm10.chrom.sizes gencode.vM25.annotation.gtf.gz mm10-blacklist.v2.bed.gz | awk '{print $5, $9}'
```

```text
64
28M gencode.vM25.annotation.gtf.gz
30K mm10-blacklist.v2.bed.gz
1.4K mm10.chrom.sizes
```

## 2. Describe the samples

ChromState reads a sample table with one line per sample and mark: sample name, mark,
file. These are the first three columns of the download table:

```bash
tail -n +2 cd8_replicate_bigwigs.tsv | cut -f1-3 > samples.txt
wc -l samples.txt
head -4 samples.txt
```

```text
64 samples.txt
TN_d30_r1	H3K4me3	bigwig/GSM8699095_Naive_P14_Day30_H3K4me3_Rep1_S1.scale.bw
TN_d30_r1	H3K27ac	bigwig/GSM8699079_Naive_P14_Day30_H3K27ac_Rep1_S1.scale.bw
TN_d30_r1	H3K27me3	bigwig/GSM8699114_Naive_P14_Day30_H3K27me3_Rep1_S5.scale.bw
TN_d30_r1	H3K9me3	bigwig/GSM8699127_Naive_P14_Day30_H3K9me3_Rep1_S1.scale.bw
```

The naive cells were harvested twice, with each infected group (days 30 and 32), so TN
has eight samples and TMEM and TEX four each. A second table says which condition each
sample belongs to:

```bash
cut -f1 samples.txt | uniq | awk '{c = $1; sub(/_.*/, "", c); print $1 "\t" c}' > groups.tsv
cut -f2 groups.tsv | sort | uniq -c
```

```text
      4 TEX
      4 TMEM
      8 TN
```

## 3. Choose the number of states

`chromstate selectk` fits several numbers of states on part of the data and scores each
on the rest:

```bash
chromstate selectk --manifest samples.txt --chrom-sizes mm10.chrom.sizes --chroms chr11 \
                   --blacklist mm10-blacklist.v2.bed.gz \
                   --candidates 6,8,10,12 -o selectk_out
```

```text
[chromstate] 64 input files, 610,413 bins
[chromstate] matrix 9,259,808 x 4 (16 samples)
[chromstate] WARNING: median_ratio normalisation assumes no global change in mark abundance between samples. If this experiment involves a perturbation expected to change a mark genome-wide (EZH2i, DNMTi, LSD1i), use spike-in normalisation instead -- otherwise the global effect will be normalised away.

[chromstate] best K by held-out likelihood: 12
K=  6  heldout/bin=0.5250
K=  8  heldout/bin=0.5142
K= 10  heldout/bin=0.8363
K= 12  heldout/bin=2.2687
 n_states  train_loglik  heldout_loglik  heldout_loglik_per_bin           bic           aic  restart_spread  n_params
        6  4.001662e+06    1.188668e+06                0.524985 -8.002015e+06 -8.003157e+06    2.926790e+06        83
        8  3.826779e+06    1.164227e+06                0.514191 -7.651556e+06 -7.653304e+06    8.545524e+02       127
       10  6.117603e+06    1.893635e+06                0.836340 -1.223238e+07 -1.223485e+07    1.494235e+05       179
       12  1.618043e+07    5.136669e+06                2.268653 -3.235709e+07 -3.236038e+07    8.060437e+06       239
```

The table is also saved as `selectk_out/model_selection.tsv`, and drawn in
`selectk_out/model_selection.pdf`. The score, the log-likelihood per bin on the held-out
part (`heldout/bin`), should rise with more states and level off. Here it does not: it
dips from six to eight states and then jumps at ten and twelve, and `restart_spread`
shows that different starts of the same fit end far apart. This is typical of coverage
tracks, which ChromState models on a log scale; with aligned reads (BAM files) the
count model gives a smoother curve.

When the curve gives no clear answer, choose the number of states you can still
interpret, and check that the states make sense (section 5). We use ten.

## 4. Run the analysis

`chromstate run` does the whole analysis in one command: it fits the model jointly on all
16 samples, scores every bin, summarises every gene, and compares the conditions using
the replicates. The options:

| Option | Meaning |
|---|---|
| `--manifest`, `--chrom-sizes`, `--chroms`, `--blacklist` | the input, as above |
| `-k 10` | number of states |
| `--gtf` | genes: promoters, gene bodies and the regulatory window around each gene |
| `--groups groups.tsv` | which samples are replicates of which condition |
| `--resolution 200` | score at the 200 bp of the fit (the default, 10 bp, is finer and slower) |
| `--max-restarts 4` | at most four starts of the fit (see below) |

```bash
chromstate run --manifest samples.txt --chrom-sizes mm10.chrom.sizes --chroms chr11 \
               --blacklist mm10-blacklist.v2.bed.gz \
               --gtf gencode.vM25.annotation.gtf.gz --groups groups.tsv \
               -k 10 --resolution 200 --max-restarts 4 -o run_out
```

```text
[chromstate] 518,400 bins per sample at 200 bp; in-memory run needs about 0.6 GB (counts 0.1, size factors 0.1, scores 0.3); streaming peak about 0.3 GB
[chromstate] 64 input files, 518,452 bins of 200 bp (gene mode)
[chromstate] WARNING: median_ratio normalisation assumes no global change in mark abundance between samples. If this experiment involves a perturbation expected to change a mark genome-wide (EZH2i, DNMTi, LSD1i), use spike-in normalisation instead -- otherwise the global effect will be normalised away.
[chromstate] pooled 8,075,136 fine bins into 8,075,136 bins of 200 bp
[chromstate] fitting 10 states …
[chromstate] scoring 8,075,136 bins at 200 bp …
[chromstate] quantifying 55,401 genes …
[chromstate] done in 3876.4 s -> run_out
```

The fit uses the 200 bp bins of every sample on chr11 (8 million rows); most of the time
goes into it. `--max-restarts 4` caps how often it starts again from a new initial point.
`REPORT.md` records how many starts reached the best fit; if only one did, the warning
in the log says so, and more starts or fewer states give a more trustworthy fit.

The output folder:

```bash
ls run_out run_out/*/ | head -70
```

```text
run_out:
differential
figures
genes
model
REPORT.md
scores
summary

run_out/differential/:
promoter_figures
promoter_genome_state_tests.tsv
promoter_NOTES.md
promoter_region_state_anova.tsv
promoter_region_state_tests.tsv
promoter_regions_TN_vs_TEX.tsv
promoter_regions_TN_vs_TMEM.tsv
promoter_state_summary.tsv
promoters_TN_vs_TEX.tsv
promoters_TN_vs_TMEM.tsv

run_out/figures/:
condition_differences.pdf
emissions.pdf
gene_alluvial_by_class.pdf
gene_alluvial_distal_by_class.pdf
gene_alluvial_distal.pdf
gene_alluvial.pdf
noise_floor_TN_vs_TEX.pdf
noise_floor_TN_vs_TMEM.pdf
pattern_counts.pdf
region_alluvial_by_class.pdf
region_alluvial.pdf
state_percentages.pdf
state_strength.pdf
state_tests.pdf
volcano_promoters_TN_vs_TEX.pdf
volcano_promoters_TN_vs_TMEM.pdf

run_out/genes/:
candidate_elements.tsv
distal_category_counts.tsv
distal_dominant_states.tsv
distal_pattern_counts.tsv
gene_quantification.tsv.gz
promoter_category_counts.tsv
promoter_dominant_states.tsv
promoter_pattern_counts.tsv

run_out/model/:
emissions.tsv
states.tsv
transitions.tsv

run_out/scores/:
state_scores.tsv.gz
TEX_r1_segments.bed
TEX_r2_segments.bed
TEX_r3_segments.bed
TEX_r4_segments.bed
TMEM_r1_segments.bed
TMEM_r2_segments.bed
TMEM_r3_segments.bed
TMEM_r4_segments.bed
TN_d30_r1_segments.bed
TN_d30_r2_segments.bed
TN_d30_r3_segments.bed
TN_d30_r4_segments.bed
TN_d32_r1_segments.bed
TN_d32_r2_segments.bed
```

`REPORT.md` summarises the run in words. The rest is organised by question:

| Folder | Content |
|---|---|
| `model/` | the states: mark signal (`emissions.tsv`), names and naming rules (`states.tsv`) |
| `scores/` | state scores per bin and sample, and one segment BED per sample |
| `summary/` | share of the genome in each state, per sample and condition, with tests |
| `genes/` | per gene and sample: how much of the promoter, body and regulatory window is in each state |
| `differential/` | per promoter: the change in each state between conditions, against the replicate variation |
| `figures/` | plots of all of the above, as PDF |

## 5. The states

```bash
cut -f2,4 run_out/model/states.tsv | column -t -s $'\t'
grep "Fitted" run_out/REPORT.md
```

```text
label     rule
Het_1     fold over genome mean: H3K9me3 1.7x
Het_2     fold over genome mean: H3K9me3 4.4x
Quies_1   fold over genome mean: no mark enriched
Quies_2   fold over genome mean: no mark enriched
Het_3     fold over genome mean: H3K9me3 3.6x
Quies_3   fold over genome mean: no mark enriched
EnhA      fold over genome mean: H3K27ac 1.6x
ReprPCWk  fold over genome mean: H3K27me3 2.5x
ReprPC    fold over genome mean: H3K27me3 9.8x, H3K4me3 2.1x, H3K9me3 1.1x
TssA      fold over genome mean: H3K27ac 17.4x, H3K4me3 16.4x
Fitted 10 states on 8,075,136 pooled bins (log-likelihood 7,167,967.2, 3 restarts, best reached 3 times).
```

Each state is named after the marks it carries, compared with their average along the
chromosome:

- `TssA`, H3K27ac and H3K4me3 at about 17 times the average: active promoters;
- `ReprPC`, H3K27me3 at ten times the average with some H3K4me3: Polycomb-repressed
  promoters, including the bivalent ones (H3K4me3 together with H3K27me3), which do not
  get a state of their own at ten states;
- `ReprPCWk` (weak Polycomb) and `EnhA` (weak H3K27ac, enhancer-like);
- three H3K9me3 states (`Het_1`–`Het_3`) and three with no enriched mark
  (`Quies_1`–`Quies_3`), which together cover most of the chromosome.

All three starts reached the same best fit, which is what we want to see.

<img src="../figures/tutorial2/emissions.png" alt="Mark signal in each state" width="480">

*`figures/emissions.pdf`: mean signal of each mark in each state.*

## 6. How much of the chromosome is in each state?

`summary/state_summary_per_condition.tsv` gives the share of the bins in each state, as
the mean over the replicates of a condition. `summary/state_tests.tsv` tests whether the
share differs between conditions, against the variation between replicates. The states
whose share changes by that test (`q_rep` below 0.05):

```bash
awk -F'\t' 'NR == 1 || $16 == "True"' run_out/summary/state_tests.tsv | cut -f1-6,14 | column -t
```

```text
condition  reference  state     pct_ref  pct     delta_pct  q_rep
TMEM       TN         Het_1     9.8105   6.3608  -3.4497    0.039131
TMEM       TN         Het_2     8.9349   13.189  4.254      4.8752e-05
TMEM       TN         Quies_1   14.835   12.766  -2.0693    0.019237
TMEM       TN         ReprPC    1.3031   1.6682  0.36514    0.019237
TEX        TN         ReprPCWk  3.2921   5.4691  2.177      0.044908
```

`pct_ref` and `pct` are the percentage of chr11 in the state in TN and in the other
condition, `delta_pct` the difference and `q_rep` the false discovery rate of a t-test
across the replicates. The active promoter state covers 2.8% of the chromosome in all
three conditions. The changes are in the large, low-signal states, and in Polycomb:
strong Polycomb gains in TMEM (1.3% to 1.7%) and weak Polycomb in TEX (3.3% to 5.5%).

The table also has `p_block` and `q_block`, from a bootstrap over 100 kb blocks of the
chromosome. That test does not use the replicates and calls almost every state
significant; use the replicate test when you have replicates.

<img src="../figures/tutorial2/state_percentages.png" alt="Share of each state per sample" width="560">

*`figures/state_percentages.pdf`: share of each state, per condition.*

## 7. Promoters

For every gene, `genes/gene_quantification.tsv.gz` gives the fraction of its promoter
(TSS ± 1 kb), body and regulatory window in each state, per sample.
`genes/promoter_dominant_states.tsv` reduces each promoter to its main state in each
condition, and the alluvial plot follows the promoters from one condition to the next:

<img src="../figures/tutorial2/gene_alluvial.png" alt="Main promoter state in each condition" width="560">

The patterns, counted over the 2,897 promoters on chr11 (main state in TN > TMEM > TEX):

```bash
head -9 run_out/genes/promoter_pattern_counts.tsv | column -t
```

```text
pattern                  n_genes  fraction
Quies_3>Quies_3>Quies_3  949      0.32758
TssA>TssA>TssA           761      0.26269
Quies_1>Quies_1>Quies_1  154      0.053158
Quies_2>Quies_2>Quies_2  115      0.039696
Quies_2>Quies_2>Quies_3  72       0.024853
Het_2>Het_2>Het_2        70       0.024163
Quies_2>Quies_3>Quies_3  51       0.017604
Quies_1>Quies_3>Quies_3  42       0.014498
```

A third of the promoters are quiescent in all three conditions (mostly genes not
expressed in T cells) and a quarter are active in all three. Most promoters keep their
main state; the next section asks which ones change.

## 8. Which promoters change?

With replicates, ChromState asks for each promoter and state whether the difference
between two conditions is larger than the differences between replicates of the same
condition. The report gives the test and the number of promoters that pass, first for
TMEM and then for TEX against TN:

```bash
grep "Differential promoters" run_out/REPORT.md | cut -c1-120
grep -o "[0-9]* region(s) pass FDR 0.05; [0-9]* also clear the replicate noise floor of [0-9.]*" run_out/REPORT.md
```

```text
Differential promoters TN vs TMEM: Moderated t-test on logit state occupancy across replicates, 8 versus 4 samples, 2897
Differential promoters TN vs TEX: Moderated t-test on logit state occupancy across replicates, 8 versus 4 samples, 2897
188 region(s) pass FDR 0.05; 47 also clear the replicate noise floor of 0.670.
282 region(s) pass FDR 0.05; 65 also clear the replicate noise floor of 0.670.
```

Two filters are applied. The test (moderated t-test across replicates, false discovery
rate 0.05) keeps promoters whose change is consistent across the replicates. The noise
floor keeps those whose change is also large: larger than the change between two
groups of replicates of the same condition. Promoters that pass both are marked
`confident_change`. The strongest, TEX against TN:

```bash
f=run_out/differential/promoters_TN_vs_TEX.tsv
(head -1 $f; awk -F'\t' '$29 == "True"' $f | sort -t$'\t' -k27,27g) | cut -f2,10,22,23,27 | head -16 | column -t
```

```text
gene_name  tv_distance  top_gain  top_loss  qvalue
Havcr2     0.99999      TssA      Quies_3   1.2923e-10
Gm11695    1            Quies_3   TssA      1.2923e-10
Ccl5       0.86942      TssA      Quies_3   2.6134e-08
Lgalsl     0.88128      TssA      Quies_3   6.2026e-08
Itgae      0.8947       Quies_3   TssA      1.2119e-07
Slc16a5    0.99992      Quies_3   TssA      1.2119e-07
Ccl3       0.97837      TssA      Quies_3   2.3029e-07
Wipi1      0.84395      ReprPC    TssA      6.784e-07
Tk1        0.97724      TssA      Quies_3   1.2311e-06
Ccr7       0.98441      Quies_3   TssA      1.2311e-06
Gm27511    0.88338      Quies_3   TssA      1.2311e-06
Nsg2       0.99993      Quies_3   TssA      4.5525e-06
Cd79b      0.75883      Quies_3   TssA      4.5525e-06
Pcgf2      0.92519      TssA      Quies_3   4.6399e-06
Afmid      0.9322       TssA      Quies_3   6.0859e-06
```

(The column numbers above are for ten states; each state adds a `delta_` column.)
`tv_distance` is the fraction of the promoter's state composition that changes (0 to 1),
`top_gain` and `top_loss` the states that gain and lose most. The list starts with genes
known to change in exhausted T cells: *Havcr2* (TIM-3), *Ccl5* and *Ccl3* gain an active
promoter, while *Ccr7*, a homing receptor of naive cells, and *Itgae* (CD103) lose
theirs.

<img src="../figures/tutorial2/volcano_promoters_TN_vs_TEX.png" alt="Volcano plot of promoter changes, TEX against TN" width="460">

*`figures/volcano_promoters_TN_vs_TEX.pdf`.*

## Next steps

- [Tutorial 3](https://helenhuangmath.github.io/ChromState/docs/tutorial_expression.html):
  which of these states predict gene expression, with `chromstate predict`.
- [Tutorial 4](https://helenhuangmath.github.io/ChromState/docs/tutorial_views.html):
  figures that compare state calls between conditions, with `chromstate fit` and
  `chromstate views`.
