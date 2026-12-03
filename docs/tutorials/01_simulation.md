<!-- Built by tools/run_tutorial.py from 01_simulation.src.md: every output block below was printed by that run. Edit the source, not this file. -->

# Tutorial 1 — Getting started with simulated data

This tutorial runs ChromState end to end on a small simulated experiment: two
conditions, six histone marks, two short chromosomes. Because the data are simulated,
every state is known in advance, so you can see what ChromState gets right before
using it on your own data. Everything here runs in about a minute on a laptop.

We will:

1. generate the data and a first report with `chromstate demo`;
2. choose the number of states with `chromstate selectk`;
3. fit the model with `chromstate fit`;
4. compare the two conditions with `chromstate views`.

## Setup

Install ChromState (see [Installation](https://helenhuangmath.github.io/ChromState/docs/INSTALL.html)):

```bash
pip install "chromstate[all] @ git+https://github.com/helenhuangmath/ChromState.git"
```

```bash
chromstate --version
```

```text
1.1.0
```

## 1. Simulate an experiment

`chromstate demo` simulates the experiment, writes it to disk as ordinary input files,
analyses it, and checks the result against the known truth.

```bash
chromstate demo -o demo_out
```

```text
[demo] writing simulated BED read files + ChromHMM-style manifest
[demo] loaded 12,000 bin-rows x 6 marks from 12 files
[demo] BED round-trip fidelity vs in-memory counts: r = 1.0000
[demo] fitting ChromState (negative-binomial HMM, joint across both samples)
[demo] restarts run: 5, 5 reached the best optimum
[demo] state recovery vs ground truth: ARI=0.993 accuracy=0.996
[demo] states found: Quies, ReprPC, Het, Tx, TssBiv, EnhA, TssA
[demo] quantified 12,000 bins; 0.6% of bins are low-confidence calls
[demo] bivalency detection: AUPRC=0.907 (random baseline 0.078)
[demo] differential testing: No p-values: group sizes are 1 and 1. At least 2 replicates per group are required to estimate within-group variability. Effect sizes below are descriptive only.
[demo] optimal-transport distance between conditions: 0.0285
[demo] benchmarking against ChromHMM-like, Segway-like, GMM, k-means, naive signal
[demo] rendering figures
[demo] wrote 13 figures to demo_out/figures
[demo] report written to demo_out/REPORT.md
[demo] finished in 22.8s
```

The simulated reads are in `demo_out/data`, next to a sample table in the format
ChromHMM uses: one line per sample and mark, then the file.

```bash
cat demo_out/data/cellmarkfiletable.txt
```

```text
control	H3K4me3	control_H3K4me3.bed		bed
control	H3K4me1	control_H3K4me1.bed		bed
control	H3K27ac	control_H3K27ac.bed		bed
control	H3K36me3	control_H3K36me3.bed		bed
control	H3K27me3	control_H3K27me3.bed		bed
control	H3K9me3	control_H3K9me3.bed		bed
treated	H3K4me3	treated_H3K4me3.bed		bed
treated	H3K4me1	treated_H3K4me1.bed		bed
treated	H3K27ac	treated_H3K27ac.bed		bed
treated	H3K36me3	treated_H3K36me3.bed		bed
treated	H3K27me3	treated_H3K27me3.bed		bed
treated	H3K9me3	treated_H3K9me3.bed		bed
```

```bash
head -3 demo_out/data/control_H3K4me3.bed
```

```text
chr1	953	954	r	0	+
chr1	1566	1567	r	0	+
chr1	1424	1425	r	0	+
```

Each line of a BED file is one read. The two samples, `control` and `treated`, share
the same chromatin except in one place: in `treated`, half of the bivalent promoters
(H3K4me3 together with H3K27me3) have become active promoters.

The demo writes a report, `demo_out/REPORT.md`, with its checks against the truth. The
first lines:

```bash
sed -n '/## State recovery/,/States discovered/p' demo_out/REPORT.md
```

```text
## State recovery

- Adjusted Rand index vs truth: **0.993**
- Accuracy after optimal state matching: **0.996**
- States discovered: Quies, ReprPC, Het, Tx, TssBiv, EnhA, TssA
```

An adjusted Rand index of 1 would mean every bin is in the right state. The rest of
this tutorial does the same analysis step by step on the files in `demo_out/data`, the
way you would on your own data.

## 2. Choose the number of states

`chromstate selectk` fits each candidate number of states on part of the genome and
scores it on the rest:

```bash
chromstate selectk --manifest demo_out/data/cellmarkfiletable.txt \
                   --chrom-sizes demo_out/data/chrom.sizes \
                   --candidates 4,5,6,7,8,9 -o selectk_out
```

```text
[chromstate] 12 input files, 6,000 bins
[chromstate] matrix 12,000 x 6 (2 samples)
[chromstate] WARNING: median_ratio normalisation assumes no global change in mark abundance between samples. If this experiment involves a perturbation expected to change a mark genome-wide (EZH2i, DNMTi, LSD1i), use spike-in normalisation instead -- otherwise the global effect will be normalised away.

[chromstate] best K by held-out likelihood: 9
K=  4  heldout/bin=-13.0942
K=  5  heldout/bin=-12.8228
K=  6  heldout/bin=-12.6515
K=  7  heldout/bin=-12.2210
K=  8  heldout/bin=-12.0854
K=  9  heldout/bin=-12.0329
 n_states   train_loglik  heldout_loglik  heldout_loglik_per_bin           bic           aic  restart_spread  n_params
        4 -113660.442883   -39282.504309              -13.094168 227730.609860 227410.885767        2.467904        45
        5 -111493.603411   -38468.256322              -12.822752 223533.505612 223107.206821        0.986323        60
        6 -109957.232506   -37954.383677              -12.651461 220615.548460 220068.465011        2.028064        77
        7 -105826.704823   -36663.063984              -12.221021 212527.487713 211845.409647        0.083007        96
        8 -104915.699163   -36256.191386              -12.085397 210896.680969 210065.398325        1.497219       117
        9 -104493.022909   -36098.823185              -12.032941 210260.742998 209266.045818      378.090300       140
```

The score is the log-likelihood per bin on the held-out part (`heldout/bin`, higher is
better). `selectk` reports the highest, nine states, but most of the gain is made by
seven: the step from six to seven is the largest (+0.43), and the steps after it are
small (+0.14, +0.05). We use seven, which is also the number of states that was
simulated. On real data the score usually keeps creeping up, so look for the point where
it flattens rather than the maximum. The table is saved as
`selectk_out/model_selection.tsv` and drawn in `selectk_out/model_selection.pdf`.

## 3. Fit the model

```bash
chromstate fit --manifest demo_out/data/cellmarkfiletable.txt \
               --chrom-sizes demo_out/data/chrom.sizes \
               -k 7 -o fit_out
```

```text
[chromstate] 12 input files, 6,000 bins
[chromstate] matrix 12,000 x 6 (2 samples)
[chromstate] WARNING: median_ratio normalisation assumes no global change in mark abundance between samples. If this experiment involves a perturbation expected to change a mark genome-wide (EZH2i, DNMTi, LSD1i), use spike-in normalisation instead -- otherwise the global effect will be normalised away.
[chromstate] fitting K=7 (auto) …
[chromstate] loglik -142,402.2  converged=True restart spread 3.0
[chromstate] wrote 9 figures
[chromstate] done -> fit_out
```

```bash
ls fit_out fit_out/figures
```

```text
fit_out:
control_segments.bed
emissions.tsv
figures
occupancy.tsv
quantification.tsv.gz
states.tsv
summary.tsv
transitions.tsv
treated_segments.bed

fit_out/figures:
attribution.pdf
bivalency.pdf
confidence.pdf
coverage.pdf
emissions.pdf
occupancy.pdf
state_flow.pdf
track.pdf
transitions.pdf
```

The main outputs:

| File | Content |
|---|---|
| `states.tsv` | name, colour and naming rule of each state, and its share of the genome |
| `emissions.tsv` | mean reads per bin of each mark in each state |
| `<sample>_segments.bed` | the state of every bin, one file per sample; opens in IGV or the UCSC browser |
| `quantification.tsv.gz` | per bin and sample: the probability of every state, confidence, bivalency |
| `figures/` | the plots below, as PDF |

ChromState names each state after the marks it carries:

```bash
cut -f2,4,5 fit_out/states.tsv | column -t -s $'\t'
```

```text
label   rule                                                                            coverage_hard
Quies   fold over genome mean: no mark enriched                                         0.10641666666666667
ReprPC  fold over genome mean: H3K27me3 4.1x                                            0.13583333333333333
Het     fold over genome mean: H3K9me3 5.8x                                             0.123
Tx      fold over genome mean: H3K36me3 4.8x                                            0.16975
TssBiv  fold over genome mean: H3K27me3 2.5x, H3K4me3 1.9x, H3K4me1 1.0x, H3K27ac 0.7x  0.09866666666666667
EnhA    fold over genome mean: H3K4me1 2.8x, H3K27ac 2.0x                               0.19883333333333333
TssA    fold over genome mean: H3K4me3 4.1x, H3K27ac 2.7x, H3K4me1 1.3x                 0.1675
```

The seven simulated states are all there: active TSS (`TssA`), bivalent TSS
(`TssBiv`), active enhancer (`EnhA`), transcribed (`Tx`), Polycomb (`ReprPC`),
heterochromatin (`Het`) and quiescent (`Quies`).

<img src="../figures/tutorial1/emissions.png" alt="Mark signal in each state" width="480">

*`figures/emissions.pdf`: mean signal of each mark (columns) in each state (rows).*

<img src="../figures/tutorial1/track.png" alt="State calls along a stretch of the genome" width="640">

*`figures/track.pdf`: the state calls along part of chromosome 1.*

Every bin also has a probability for each state, not only a call. These are in
`quantification.tsv.gz`, one row per bin and sample, with these columns:

```bash
zcat fit_out/quantification.tsv.gz | head -1 | tr '\t' '\n' | column -c 100
```

```text
chrom			effective_states	bivalency_magnitude	llr_H3K4me3
start			post_Quies		bivalency_balance	llr_H3K4me1
end			post_ReprPC		signal_H3K4me3		llr_H3K27ac
sample			post_Het		signal_H3K27me3		llr_H3K36me3
state			post_Tx			biv_within_state	llr_H3K27me3
state_index		post_TssBiv		biv_between_state	llr_H3K9me3
confidence		post_EnhA		active_mass		total_llr
margin			post_TssA		repressive_mass		top_mark
entropy			bivalency_score		mixture_ambiguity
```

`post_<state>` is the probability of each state, `confidence` the probability of the
called state and `entropy` how spread the probabilities are. `bivalency_score` measures
how much H3K4me3 and H3K27me3 a bin carries together, and the `llr_<mark>` columns say
how much each mark contributed to the call.

## 4. What changed between the conditions?

`fit` also compares the first two samples. `figures/state_flow.pdf` shows, for the
bins in each state in `control`, which state they are in in `treated`:

<img src="../figures/tutorial1/state_flow.png" alt="State flow from control to treated" width="560">

Every state maps onto itself except one: the bivalent TSS row splits between bivalent
and active TSS in `treated`. That is the simulated change.

`chromstate views` draws the same comparison in other forms. It needs only the segment
files, and the emission table for one of the plots:

```bash
chromstate views --calls control=fit_out/control_segments.bed \
                 --calls treated=fit_out/treated_segments.bed \
                 --emissions fit_out/emissions.tsv -o views_out
```

```text
[chromstate] 7 states in 7 groups, 200 bp bins; 6,000 bins called in all 2 conditions (1.2 Mb)
[chromstate] chord: 7.0% of genome bins change group between control and treated
[chromstate] barcodes: skipped, needs --gtf and --genes
[chromstate] metagene: skipped, needs --gtf
[chromstate] promoters: skipped, needs --gtf
[chromstate] 8 file(s) -> views_out
```

<img src="../figures/tutorial1/alluvial_genome.png" alt="Alluvial plot from control to treated" width="380">
<img src="../figures/tutorial1/chord_genome_control_to_treated.png" alt="Chord diagram of the bins that change" width="380">

*Left: every bin, by state group, in `control` and `treated`. Right: only the bins that
change group.*

7% of the bins change group, and the only large ribbon is the one from bivalent to
active TSS: the change that was simulated.

## 5. How does ChromState compare with other methods?

`chromstate compare` fits other chromatin-state models (a ChromHMM-like binarised
model, a Segway-like Gaussian model, a Gaussian mixture and k-means) to the same
simulated bins and scores them all against the truth:

```bash
chromstate compare -o benchmark_out
```

```text
[chromstate] running benchmark (n_bins=4000) …

[chromstate] done -> benchmark_out

=== methods ===
                   method   ari   ami  matched_accuracy  biv_auprc  biv_auroc  signal_spearman  overconfidence  frac_saturated  mean_entropy  runtime_s                                                           notes  v_measure  n_states_used  accuracy  mean_confidence  brier   ece  signal_pearson  signal_n  biv_baseline_auprc  biv_n_positive
      ChromState (NB-HMM) 0.990 0.982             0.995      0.998      1.000            0.960           0.000           0.958         0.007       4.27                    counts modelled directly; magnitude retained      0.982            7.0     0.995            0.996  0.008 0.002           0.782   24000.0               0.053            1263
ChromHMM-like (Bernoulli) 0.773 0.773             0.829      0.239      0.912            0.855           0.087           0.593         0.108       1.57 signal binarised at p<0.0001; 10.6% of bin-marks called present      0.773            7.0     0.833            0.919  0.260 0.087           0.786   24000.0               0.053            1263
   Segway-like (Gaussian) 0.987 0.977             0.994      0.995      0.999            0.959           0.001           0.959         0.007       2.93                        continuous signal, Gaussian on log scale      0.977            7.0     0.994            0.995  0.010 0.002           0.790   24000.0               0.053            1263
   GMM (no spatial model) 0.394 0.605             0.625      0.947      0.977            0.833           0.352           0.831         0.032       0.46                bins treated as independent; no domain structure      0.605            7.0     0.625            0.977  0.731 0.352           0.468   24000.0               0.053            1263
                  k-means 0.875 0.865             0.943      0.837      0.972            0.958           0.057           1.000         0.000       1.76           hard assignment; posterior is one-hot by construction      0.865            7.0     0.943            1.000  0.114 0.057           0.780   24000.0               0.053            1263
  Naive signal (no model)   NaN   NaN               NaN      0.870      0.973              NaN             NaN             NaN           NaN       0.00             reference point: two tracks, one formula, no states        NaN            NaN       NaN              NaN    NaN   NaN             NaN       NaN               0.053            1263

=== binarization ===
    mark  frac_present  n_present  min_count_present  max_count_present  fold_range_collapsed  cv_within_present
 H3K4me3         0.118       2830               16.0              120.0                 7.500              0.455
 H3K4me1         0.096       2315               18.0              123.0                 6.833              0.395
 H3K27ac         0.126       3019               18.0              100.0                 5.556              0.381
H3K36me3         0.111       2675               15.0              128.0                 8.533              0.441
H3K27me3         0.080       1925               12.0              104.0                 8.667              0.442
 H3K9me3         0.102       2441               13.0               89.0                 6.846              0.415

=== normalization ===
      method  estimated_factor  correct_factor  biology_absorbed  true_retention  log2_error  preserves_global_loss
       depth             0.430           1.207             0.356            0.35      -1.490                  False
median_ratio             0.429           1.207             0.355            0.35      -1.494                  False
     spikein             1.207           1.207             1.000            0.35       0.000                   True

=== perturbation ===
                   method  responder_auprc  responder_auroc  baseline_auprc  n_responders  mean_tv_responder  mean_tv_static
      ChromState (NB-HMM)            0.985            0.999           0.032           260              0.979           0.013
ChromHMM-like (Bernoulli)            0.520            0.969           0.032           260              0.888           0.118
   Segway-like (Gaussian)            0.976            0.999           0.032           260              0.979           0.016
```

The same tables are saved in `benchmark_out/` (`methods.tsv`, `binarization.tsv`,
`normalization.tsv`, `perturbation.tsv`). In `methods`, `ari` and `matched_accuracy`
measure how well the states are recovered, `biv_auprc` how well bivalent bins are found,
and `ece` how well the probabilities are calibrated (lower is better). The binarised
ChromHMM-like model recovers the states less well (ARI 0.77 against 0.99) and finds
bivalent bins much less well (AUPRC 0.24 against 1.00): bivalency is about how much
H3K4me3 and H3K27me3 a bin carries, and binarising the marks throws the amounts away.
`perturbation` is the same story for the bins that change between conditions.
`normalization` shows why a spike-in matters when a treatment removes a mark from the
whole genome: depth and median-ratio scaling hide that loss, spike-in scaling keeps it.

Data simulated from ChromState's own model favour ChromState, so this is a check that
the method works, not evidence that it is better. Comparisons on real data are on the
[benchmarks page](https://helenhuangmath.github.io/ChromState/docs/benchmarks.html).

## Next steps

- [Tutorial 2](https://helenhuangmath.github.io/ChromState/docs/tutorial_cd8.html)
  runs `chromstate run` on CUT&RUN from CD8 T cells with replicates, including tests
  for differences between conditions.
- [Tutorial 4](https://helenhuangmath.github.io/ChromState/docs/tutorial_views.html)
  covers `chromstate views` in detail.
- Every command has a reference page under
  [Commands](https://helenhuangmath.github.io/ChromState/docs/subcommands_index.html).
