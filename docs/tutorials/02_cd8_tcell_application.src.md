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

```bash run
chromstate --version
```

## 1. Download the data

GEO has a coverage track (bigWig) for every sample. The table
[`cd8_replicate_bigwigs.tsv`](https://github.com/helenhuangmath/ChromState/blob/main/docs/tutorials/data/cd8_replicate_bigwigs.tsv)
lists the 64 tracks we use: 16 samples × 4 marks, with the name we give each sample and
the GEO address of the file.

```bash hidden
# until this table is on GitHub's main branch, take it from the working tree
cp "$REPO/docs/tutorials/data/cd8_replicate_bigwigs.tsv" .
```

```bash run
wget -q -nc https://raw.githubusercontent.com/helenhuangmath/ChromState/main/docs/tutorials/data/cd8_replicate_bigwigs.tsv
head -5 cd8_replicate_bigwigs.tsv | cut -f1-3
```

Download the tracks, the chromosome sizes, the gene annotation and the ENCODE blacklist
of mm10 (regions with artefactual signal in every experiment):

```bash run
mkdir -p bigwig
tail -n +2 cd8_replicate_bigwigs.tsv | cut -f4 | wget -q -nc -P bigwig -i -
ls bigwig | wc -l
wget -q -nc https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes
wget -q -nc https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz
wget -q -nc https://github.com/Boyle-Lab/Blacklist/raw/master/lists/mm10-blacklist.v2.bed.gz
ls -lh mm10.chrom.sizes gencode.vM25.annotation.gtf.gz mm10-blacklist.v2.bed.gz | awk '{print $5, $9}'
```

## 2. Describe the samples

ChromState reads a sample table with one line per sample and mark: sample name, mark,
file. These are the first three columns of the download table:

```bash run
tail -n +2 cd8_replicate_bigwigs.tsv | cut -f1-3 > samples.txt
wc -l samples.txt
head -4 samples.txt
```

The naive cells were harvested twice, with each infected group (days 30 and 32), so TN
has eight samples and TMEM and TEX four each. A second table says which condition each
sample belongs to:

```bash run
cut -f1 samples.txt | uniq | awk '{c = $1; sub(/_.*/, "", c); print $1 "\t" c}' > groups.tsv
cut -f2 groups.tsv | sort | uniq -c
```

## 3. Choose the number of states

`chromstate selectk` fits several numbers of states on part of the data and scores each
on the rest:

```bash run
chromstate selectk --manifest samples.txt --chrom-sizes mm10.chrom.sizes --chroms chr11 \
                   --blacklist mm10-blacklist.v2.bed.gz \
                   --candidates 6,8,10,12 -o selectk_out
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

```bash run
chromstate run --manifest samples.txt --chrom-sizes mm10.chrom.sizes --chroms chr11 \
               --blacklist mm10-blacklist.v2.bed.gz \
               --gtf gencode.vM25.annotation.gtf.gz --groups groups.tsv \
               -k 10 --resolution 200 --max-restarts 4 -o run_out
```

The fit uses the 200 bp bins of every sample on chr11 (8 million rows); most of the time
goes into it. `--max-restarts 4` caps how often it starts again from a new initial point.
`REPORT.md` records how many starts reached the best fit; if only one did, the warning
in the log says so, and more starts or fewer states give a more trustworthy fit.

The output folder:

```bash run
ls run_out run_out/*/ | head -70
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

```bash run
cut -f2,4 run_out/model/states.tsv | column -t -s $'\t'
grep "Fitted" run_out/REPORT.md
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

```bash hidden
mkdir -p "$REPO/docs/figures/tutorial2"
python "$REPO/tools/pdf_to_png.py" "$REPO/docs/figures/tutorial2" --width 1400 \
    run_out/figures/emissions.pdf run_out/figures/state_percentages.pdf \
    run_out/figures/gene_alluvial.pdf run_out/figures/volcano_promoters_TN_vs_TEX.pdf
```

<img src="../figures/tutorial2/emissions.png" alt="Mark signal in each state" width="480">

*`figures/emissions.pdf`: mean signal of each mark in each state.*

## 6. How much of the chromosome is in each state?

`summary/state_summary_per_condition.tsv` gives the share of the bins in each state, as
the mean over the replicates of a condition. `summary/state_tests.tsv` tests whether the
share differs between conditions, against the variation between replicates. The states
whose share changes by that test (`q_rep` below 0.05):

```bash run
awk -F'\t' 'NR == 1 || $16 == "True"' run_out/summary/state_tests.tsv | cut -f1-6,14 | column -t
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

```bash run
head -9 run_out/genes/promoter_pattern_counts.tsv | column -t
```

A third of the promoters are quiescent in all three conditions (mostly genes not
expressed in T cells) and a quarter are active in all three. Most promoters keep their
main state; the next section asks which ones change.

## 8. Which promoters change?

With replicates, ChromState asks for each promoter and state whether the difference
between two conditions is larger than the differences between replicates of the same
condition. The report gives the test and the number of promoters that pass, first for
TMEM and then for TEX against TN:

```bash run
grep "Differential promoters" run_out/REPORT.md | cut -c1-120
grep -o "[0-9]* region(s) pass FDR 0.05; [0-9]* also clear the replicate noise floor of [0-9.]*" run_out/REPORT.md
```

Two filters are applied. The test (moderated t-test across replicates, false discovery
rate 0.05) keeps promoters whose change is consistent across the replicates. The noise
floor keeps those whose change is also large: larger than the change between two
groups of replicates of the same condition. Promoters that pass both are marked
`confident_change`. The strongest, TEX against TN:

```bash run
f=run_out/differential/promoters_TN_vs_TEX.tsv
(head -1 $f; awk -F'\t' '$29 == "True"' $f | sort -t$'\t' -k27,27g) | cut -f2,10,22,23,27 | head -16 | column -t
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
