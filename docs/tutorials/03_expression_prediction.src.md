# Tutorial 3 — Which chromatin states predict gene expression?

Chromatin states are useful when they tell us something about the genes. In this
tutorial we take the states from
[Tutorial 2](https://helenhuangmath.github.io/ChromState/docs/tutorial_cd8.html) and
ask, with `chromstate predict`:

1. how well the chromatin of a gene predicts its expression level;
2. how well the *change* in chromatin between naive and exhausted cells predicts the
   change in expression;
3. which states carry that information, and whether the promoter or the gene body
   matters more.

The answer is measured on genes the model has not seen, so a state ranks high only if it
predicts genes in general, not if it fits a few.

**Before you start.** Run Tutorial 2 first, in the same folder: this tutorial reads
`run_out/genes/gene_quantification.tsv.gz` and `groups.tsv`. It takes a few minutes.

## Setup

The RNA-seq of the same cells (GEO
[GSE285248](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE285248)) was analysed
with DESeq2. The tutorial uses three tables from that analysis, stored with the
tutorials:

| File | Content |
|---|---|
| `rna_log2_expression.tsv.gz` | log2 normalised expression, mean of the replicates of each condition |
| `rna_de_TEX_vs_TN.tsv.gz` | DESeq2 result, exhausted against naive |
| `rna_de_TMEM_vs_TN.tsv.gz` | DESeq2 result, memory against naive |

```bash hidden
# until these tables are on GitHub's main branch, take them from the working tree
cp "$REPO"/docs/tutorials/data/rna_*.tsv.gz .
```

```bash run
for f in rna_log2_expression.tsv.gz rna_de_TEX_vs_TN.tsv.gz rna_de_TMEM_vs_TN.tsv.gz; do
  wget -q -nc https://raw.githubusercontent.com/helenhuangmath/ChromState/main/docs/tutorials/data/$f
done
zcat rna_log2_expression.tsv.gz | head -3
zcat rna_de_TEX_vs_TN.tsv.gz | head -3
```

The gene identifiers have no version (`ENSMUSG00000102269`), while those of the GENCODE
annotation used in Tutorial 2 do (`ENSMUSG00000102269.1`). ChromState matches them
either way.

## 1. Expression level

The level task predicts each gene's expression in each sample from that sample's
chromatin. The expression table has one column per condition; `--groups` tells
`predict` which samples belong to each condition, and every sample is given its
condition's expression. The values are already on a log2 scale, hence
`--expression-is-log`.

```bash run
chromstate predict --genes run_out/genes/gene_quantification.tsv.gz \
                   --expression rna_log2_expression.tsv.gz --expression-is-log \
                   --groups groups.tsv -o predict_level
```

The last line before "wrote" is the summary: on genes held out from the fit, the
predicted expression correlates with the measured expression at Spearman ρ 0.78. The
warning says that, with one chromosome, the genes are held out in blocks of neighbouring
genes rather than by chromosome.

```bash run
ls predict_level
```

### How well does chromatin predict expression?

`representation_scores.tsv` compares several descriptions of the same genes: the full
quantitative state composition that ChromState computes, simpler summaries of it, the
single most likely state (what a segmentation gives), and the raw mark signal without
any states.

The first column repeats the task, so we leave it out:

```bash run
cut -f2- predict_level/representation_scores.tsv | column -t
```

`spearman` is the correlation between predicted and measured expression on held-out
genes, with its 95% interval (`rho_lo`, `rho_hi`). The quantitative states (ρ 0.78)
predict expression level better than the raw marks without states (0.76), and much
better than a single state label per region (`top_state`, 0.67), which is what a
segmentation alone gives. Adding the raw signal to the states changes little.

<img src="../figures/tutorial3/level_representations.png" alt="Held-out correlation for each description of the genes" width="420">

### Which states matter?

`state_importance.tsv` gives two numbers for every state. `marginal_rho` is how well
that state alone predicts expression. `unique_r2` is how much the full model loses when
that state is scrambled, that is, the information no other state can replace.

```bash run
cut -f1-7 predict_level/state_importance.tsv | column -t
```

The active promoter state is the one no other state can replace (`unique_r2` 0.26).
Several states predict expression about as well on their own (`marginal_rho` 0.6 to
0.7), including `Quies_1`, a state with no enriched mark: being free of every mark
tells as much about a gene as being active, and the two carry overlapping information.
`direction` is the sign of the relation: positive for `TssA`, negative for the Polycomb
states.

### Promoter or gene body?

`P` is the promoter (TSS ± 1 kb), `B` the gene body and `E` the regulatory window
around the gene, without the promoter:

```bash run
cut -f2- predict_level/part_ranking.tsv | column -t
```

Promoter and gene body together (`P+B`) predict best. The body alone does better than
the promoter alone, because active marks spread into the bodies of highly expressed
genes. The surrounding window (`E`) adds nothing for expression level.

## 2. Expression change

The change task asks whether the genes whose chromatin changes between two conditions
are the ones whose expression changes. It needs a fold-change table and the two
conditions, here exhausted over naive:

```bash run
chromstate predict --genes run_out/genes/gene_quantification.tsv.gz \
                   --lfc rna_de_TEX_vs_TN.tsv.gz --contrast TN,TEX \
                   --groups groups.tsv -o predict_change
```

```bash run
cut -f2- predict_change/representation_scores.tsv | column -t
cut -f1-7 predict_change/state_importance.tsv | column -t
```

Change is harder to predict than level: ρ 0.48 for the quantitative states, on 1,576
genes with a DESeq2 result. The order of the descriptions is the same, and the gap to
the single state label is larger (0.29): a label rarely changes when the chromatin of a
promoter shifts part of the way, while the state composition records the shift. Again
the active promoter state carries most of the information (`unique_r2` 0.17), followed
by the quiescent and Polycomb states, whose loss or gain goes with genes being switched
on or off.

<img src="../figures/tutorial3/change_state_importance.png" alt="Held-out R squared lost when each state is scrambled" width="420">

*`predict_change/figures/state_importance.pdf`: the information lost when each state is
scrambled, with 95% intervals.*

To ask the same for memory cells, give `rna_de_TMEM_vs_TN.tsv.gz` and `--contrast TN,TMEM`.

```bash hidden
mkdir -p "$REPO/docs/figures/tutorial3"
ls predict_level/figures predict_change/figures
python "$REPO/tools/pdf_to_png.py" "$REPO/docs/figures/tutorial3" --width 1400 --prefix level_ predict_level/figures/*.pdf
python "$REPO/tools/pdf_to_png.py" "$REPO/docs/figures/tutorial3" --width 1400 --prefix change_ predict_change/figures/*.pdf
ls "$REPO/docs/figures/tutorial3"
```


## 3. Reading the results

- The numbers are correlations on held-out genes. They say which states carry
  information about expression, not that a state causes it.
- One chromosome gives one group of genes, so the cross-validation cannot hold out whole
  chromosomes and uses blocks of neighbouring genes instead (the warning in the log).
  Run Tutorial 2 on more chromosomes to hold out whole chromosomes.
- The RNA and the chromatin come from different mice, so the level task pairs each
  chromatin sample with the mean expression of its condition.

## Next steps

- [Tutorial 4](https://helenhuangmath.github.io/ChromState/docs/tutorial_views.html):
  figures that compare chromatin states between conditions.
- The [`predict` reference](https://helenhuangmath.github.io/ChromState/docs/predict.html)
  lists all options, including the model (`--model`) and the number of folds.
