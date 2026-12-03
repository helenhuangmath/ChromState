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

```bash run
chromstate --version
```

## 1. Simulate an experiment

`chromstate demo` simulates the experiment, writes it to disk as ordinary input files,
analyses it, and checks the result against the known truth.

```bash run
chromstate demo -o demo_out
```

The simulated reads are in `demo_out/data`, next to a sample table in the format
ChromHMM uses: one line per sample and mark, then the file.

```bash run
cat demo_out/data/cellmarkfiletable.txt
```

```bash run
head -3 demo_out/data/control_H3K4me3.bed
```

Each line of a BED file is one read. The two samples, `control` and `treated`, share
the same chromatin except in one place: in `treated`, half of the bivalent promoters
(H3K4me3 together with H3K27me3) have become active promoters.

The demo writes a report, `demo_out/REPORT.md`, with its checks against the truth. The
first lines:

```bash run
sed -n '/## State recovery/,/States discovered/p' demo_out/REPORT.md
```

An adjusted Rand index of 1 would mean every bin is in the right state. The rest of
this tutorial does the same analysis step by step on the files in `demo_out/data`, the
way you would on your own data.

## 2. Choose the number of states

`chromstate selectk` fits each candidate number of states on part of the genome and
scores it on the rest:

```bash run
chromstate selectk --manifest demo_out/data/cellmarkfiletable.txt \
                   --chrom-sizes demo_out/data/chrom.sizes \
                   --candidates 4,5,6,7,8,9 -o selectk_out
```

The score is the log-likelihood per bin on the held-out part (`heldout/bin`, higher is
better). `selectk` reports the highest, nine states, but most of the gain is made by
seven: the step from six to seven is the largest (+0.43), and the steps after it are
small (+0.14, +0.05). We use seven, which is also the number of states that was
simulated. On real data the score usually keeps creeping up, so look for the point where
it flattens rather than the maximum. The table is saved as
`selectk_out/model_selection.tsv` and drawn in `selectk_out/model_selection.pdf`.

## 3. Fit the model

```bash run
chromstate fit --manifest demo_out/data/cellmarkfiletable.txt \
               --chrom-sizes demo_out/data/chrom.sizes \
               -k 7 -o fit_out
```

```bash run
ls fit_out fit_out/figures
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

```bash run
cut -f2,4,5 fit_out/states.tsv | column -t -s $'\t'
```

The seven simulated states are all there: active TSS (`TssA`), bivalent TSS
(`TssBiv`), active enhancer (`EnhA`), transcribed (`Tx`), Polycomb (`ReprPC`),
heterochromatin (`Het`) and quiescent (`Quies`).

```bash hidden
mkdir -p "$REPO/docs/figures/tutorial1"
python "$REPO/tools/pdf_to_png.py" "$REPO/docs/figures/tutorial1" fit_out/figures/emissions.pdf \
    fit_out/figures/track.pdf fit_out/figures/state_flow.pdf --width 1400
```

<img src="../figures/tutorial1/emissions.png" alt="Mark signal in each state" width="480">

*`figures/emissions.pdf`: mean signal of each mark (columns) in each state (rows).*

<img src="../figures/tutorial1/track.png" alt="State calls along a stretch of the genome" width="640">

*`figures/track.pdf`: the state calls along part of chromosome 1.*

Every bin also has a probability for each state, not only a call. These are in
`quantification.tsv.gz`, one row per bin and sample, with these columns:

```bash run
zcat fit_out/quantification.tsv.gz | head -1 | tr '\t' '\n' | column -c 100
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

```bash run
chromstate views --calls control=fit_out/control_segments.bed \
                 --calls treated=fit_out/treated_segments.bed \
                 --emissions fit_out/emissions.tsv -o views_out
```

```bash hidden
python - <<'PY'
# copies of the PNGs for the web page, 1400 pixels wide like the other tutorial figures
import os
from PIL import Image
dst = os.path.join(os.environ["REPO"], "docs", "figures", "tutorial1")
for name in ("alluvial_genome.png", "chord_genome_control_to_treated.png"):
    im = Image.open(os.path.join("views_out", name))
    im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
    im.save(os.path.join(dst, name), optimize=True)
PY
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

```bash run
chromstate compare -o benchmark_out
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
