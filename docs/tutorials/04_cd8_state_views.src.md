# Tutorial 4 — Comparing chromatin states between conditions

This tutorial shows how chromatin states differ between naive (TN), memory (TMEM) and
exhausted (TEX) CD8 T cells, in seven figures. It has two steps:

1. `chromstate fit` calls the states in each condition and writes one state file
   (`<sample>_segments.bed`) per condition;
2. `chromstate views` draws the figures from those files.

**The data** are those of
[Tutorial 2](https://helenhuangmath.github.io/ChromState/docs/tutorial_cd8.html), but
here we use one track per condition and mark: GEO provides tracks in which the
replicates of each condition are pooled. Pooled tracks give one clear state call per
condition, which is what these figures compare. They carry no information about
replicate variation; for tests between conditions, use `chromstate run` with replicates
as in Tutorial 2.

**Time and size.** 12 tracks, 5 GB. We analyse chromosomes 4, 11 and 15, which carry the
genes shown at the end (*Tox*, *Ccr7*, *Tcf7*, *Il7r*). The fit takes about 20 minutes
on 8 cores. Remove `--chroms` to analyse the whole genome.

## Setup

```bash
pip install "chromstate[all] @ git+https://github.com/helenhuangmath/ChromState.git"
```

Download the pooled tracks, the chromosome sizes, the gene annotation and the mm10
blacklist. If you ran Tutorial 2 in the same folder, the last three are already there
and `wget -nc` skips them.

```bash run
mkdir -p pooled
for mark in H3K4me3 H3K27ac H3K27me3 H3K9me3; do
  for cond in Naive Arm Cl13; do
    wget -q -nc -P pooled https://ftp.ncbi.nlm.nih.gov/geo/series/GSE285nnn/GSE285245/suppl/GSE285245_pool_${mark}_${cond}.bw
  done
done
ls pooled
wget -q -nc https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes
wget -q -nc https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz
wget -q -nc https://github.com/Boyle-Lab/Blacklist/raw/master/lists/mm10-blacklist.v2.bed.gz
```

`Naive`, `Arm` (LCMV Armstrong) and `Cl13` (LCMV clone 13) in the file names are TN,
TMEM and TEX.

## 1. Call the states with `chromstate fit`

The sample table has one line per condition and mark:

```bash run
for mark in H3K4me3 H3K27ac H3K27me3 H3K9me3; do
  printf "TN\t%s\tpooled/GSE285245_pool_%s_Naive.bw\n" $mark $mark
  printf "TMEM\t%s\tpooled/GSE285245_pool_%s_Arm.bw\n" $mark $mark
  printf "TEX\t%s\tpooled/GSE285245_pool_%s_Cl13.bw\n" $mark $mark
done > samples_pooled.txt
cat samples_pooled.txt
```

One model is fitted to the three conditions together, so a state means the same in all
of them. `--max-restarts 4` limits the number of times the fit starts again from a new
initial point; the default is up to 20.

```bash run
chromstate fit --manifest samples_pooled.txt --chrom-sizes mm10.chrom.sizes \
               --chroms chr4,chr11,chr15 --blacklist mm10-blacklist.v2.bed.gz \
               -k 10 --max-restarts 4 -o fit_out
```

```bash run
ls fit_out
cut -f2,4,5 fit_out/states.tsv | column -t -s $'\t'
```

Each state is named after the marks it carries, compared with their average over the
chromosomes. With ten states the fit finds an active promoter state (`TssA`, H3K27ac and
H3K4me3), a weaker state around promoters (`TssFlnk`), two Polycomb states (`ReprPC`,
`ReprPCWk`), three H3K9me3 states (`Het_1`–`Het_3`) and three states with little of any
mark (`Quies_1`–`Quies_3`). There is no separate bivalent state at this number of
states: promoters that carry H3K27me3 together with some H3K4me3 fall into `ReprPC`,
which has H3K4me3 at 1.6 times the average.

The warning in the log says that only one of the four starts reached the best fit, so a
different start could give somewhat different states. Coverage tracks, which are
modelled on a log scale, are prone to this. More starts (`--max-restarts 12`) cost more
time; fewer states give a more stable fit.

The three `*_segments.bed` files hold one state per 200 bp bin:

```bash run
head -4 fit_out/TN_segments.bed
```

## 2. Draw the figures with `chromstate views`

`chromstate views` needs the segment files, one per condition, given as
`--calls NAME=FILE`. The first one is the reference that the others are compared with.
The other inputs are optional, and each enables more figures:

| Option | Enables |
|---|---|
| `--emissions fit_out/emissions.tsv` | the state fingerprint |
| `--gtf` | promoter alluvial plot, chord diagram of promoters, gene figures |
| `--genes Tox,Ccr7,Il7r` | state barcodes along those genes (repeat for more figures) |
| `--gene-sets gene_sets.tsv` | metagene and promoter figures per gene set |

The gene sets are the genes whose expression changes between conditions in the RNA-seq
of the same cells (GEO GSE285248; DESeq2, adjusted p < 0.05 and more than two-fold),
in six groups: up or down in TMEM only, in TEX only, or in both.

```bash hidden
# until this table is on GitHub's main branch, take it from the working tree
cp "$REPO/docs/tutorials/data/gene_sets.tsv" .
```

```bash run
wget -q -nc https://raw.githubusercontent.com/helenhuangmath/ChromState/main/docs/tutorials/data/gene_sets.tsv
head -4 gene_sets.tsv
cut -f2 gene_sets.tsv | tail -n +2 | sort | uniq -c
```

```bash run
chromstate views --calls TN=fit_out/TN_segments.bed \
                 --calls TMEM=fit_out/TMEM_segments.bed \
                 --calls TEX=fit_out/TEX_segments.bed \
                 --emissions fit_out/emissions.tsv \
                 --gtf gencode.vM25.annotation.gtf.gz --gene-sets gene_sets.tsv \
                 --genes Tcf7,Ccr7,Il7r,Tox,Tbx21,Havcr2 --genes Tox,Ccr7,Il7r \
                 -o views_out
```

```bash run
ls views_out
```

```bash hidden
mkdir -p "$REPO/docs/figures/views"
rm -f "$REPO"/docs/figures/views/*.png
python - <<'PY'
# smaller copies of the PNGs for the web page
import glob, os, sys
from PIL import Image
dst = os.path.join(os.environ["REPO"], "docs", "figures", "views")
for f in sorted(glob.glob("views_out/*.png")):
    im = Image.open(f)
    w = 1400
    if im.width > w:
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    im.save(os.path.join(dst, os.path.basename(f)), optimize=True)
    print(os.path.basename(f), im.size)
PY
```

### The states: fingerprint

<img src="../figures/views/state_fingerprint.png" alt="Mark signal per state and share of the chromosomes per condition" width="560">

*Left: signal of each mark in each state; the area of a dot is relative to the state
with the most of that mark. Right: the share of the bins in each state, per condition.*

The fingerprint is the key to every other figure. The active promoter state carries
both active marks, the Polycomb state H3K27me3, and the heterochromatin states H3K9me3.
The bars show how much of the chromosomes each state covers in each condition: the
active promoter state covers about 4% and the heterochromatin and quiescent states most
of the rest.

### Where the bins go: alluvial plots

Most figures merge related states into groups (all Polycomb states into "Polycomb", and
so on). The alluvial plot puts the reference in the middle and one condition on each
side; a ribbon is the bins that are in one group in TN and in another (or the same) group
in the other condition.

<img src="../figures/views/alluvial_genome.png" alt="State group of every bin in TMEM, TN and TEX" width="460">
<img src="../figures/views/alluvial_promoters.png" alt="State group of every promoter bin in TMEM, TN and TEX" width="460">

*Left: every bin. Right: the bins within 1 kb of a transcription start site.*

Across the whole of the three chromosomes, most of the movement is between
heterochromatin, quiescent and Polycomb chromatin, which differ only in low levels of
signal. Promoters look different: about half are active, a third are Polycomb, and the
groups keep similar sizes in the three conditions. The ribbons show that this stability
hides turnover: promoters leave and join each group in about equal numbers.

### Which changes are enriched: transition matrices

<img src="../figures/views/transition_matrices.png" alt="Transition enrichment between TN and each other condition" width="760">

*Rows: state in TN; columns: state in TMEM (left) or TEX (middle). Colour: log2 of the
number of bins observed over the number expected if the conditions were independent.
Right: TEX minus TMEM.*

Here all ten states are kept and the number of bins is corrected for the size of each
state, so a rare change can stand out. The diagonal is red: most bins keep their state.
Off the diagonal, changes stay within families: active with flanking, Polycomb with weak
Polycomb, heterochromatin with heterochromatin.

### Only the bins that change: chord diagram

<img src="../figures/views/chord_promoters_TN_to_TEX.png" alt="Promoter bins that change group between TN and TEX" width="420">

*Promoter bins whose group differs between TN and TEX; a ribbon has the colour of the
group it leaves.*

The chord diagram drops the bins that keep their group (the log above gives the share
that changes: 19.7% of promoter bins between TN and TEX). The two largest exchanges are
between active TSS and Polycomb, in both directions, and between Polycomb and quiescent.

### Single genes: state barcodes

<img src="../figures/views/state_barcodes_Tox_Ccr7_Il7r.png" alt="State calls along Tox, Ccr7 and Il7r" width="560">

*One strip per condition, the gene drawn 5′ to 3′ from the arrow with 15% of its length
added on each side.*

- *Tox*, the transcription factor that drives exhaustion, gains active chromatin along
  much of its 305 kb in TEX.
- *Ccr7*, a homing receptor of naive cells, is active along the whole gene in TN; in
  TMEM it is a mix of active and Polycomb, and in TEX it is almost all Polycomb.
- *Il7r* is active in TN and TMEM; in TEX most of the gene body is quiescent.

`state_barcodes.png` shows the six genes of the first `--genes` list in the same way.

### Gene sets: metagene and promoter states

<img src="../figures/views/metagene_by_set.png" alt="State composition around the TSS per gene set" width="760">

*Share of genes in each state group at each position from 10 kb upstream to 10 kb
downstream of the TSS; one column per gene set, one row per condition.*

<img src="../figures/views/promoter_states_by_set.png" alt="Main promoter state group per gene set and condition" width="640">

*Each promoter (TSS ± 1 kb) assigned its most frequent group.*

Read the metagene figure down a column. For the genes that go down in both TMEM and TEX
(second column), the active peak at the TSS shrinks from TN to TMEM and TEX and the
Polycomb share rises. The promoter figure gives the same result as one number per gene
set: in this set, most promoters are active in TN and about half are in TEX, the rest
having moved mostly to Polycomb. Across all genes the bars barely change, so the shifts
are specific to the genes whose expression changes.

The gene sets cover only the genes on chromosomes 4, 11 and 15 (the numbers in the
metagene titles).

## Options worth knowing

- `--figures alluvial,barcodes` draws only some figures; `--skip chord` leaves some out.
- `--reference TEX` compares the other conditions with TEX; `--chord-target TMEM` draws
  the chord diagram for TMEM.
- `--state-groups table.tsv` sets your own grouping, order and names of the states (see
  the [`views` reference](https://helenhuangmath.github.io/ChromState/docs/views.html)).
- `--exclude-states` leaves states out of every count, for example a state that only
  marks unmappable sequence.
- `--font-scale 0.8` and `--formats pdf` change the type size and the file formats.

These figures show hard calls, one state per bin. They are for looking at the data; for
a statement such as "this promoter gains Polycomb in TEX" with a p-value, use replicates
and `chromstate run --groups` (Tutorial 2).
