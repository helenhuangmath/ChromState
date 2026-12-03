<!-- Built by tools/run_tutorial.py from 03_expression_prediction.src.md: every output block below was printed by that run. Edit the source, not this file. -->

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

```bash
for f in rna_log2_expression.tsv.gz rna_de_TEX_vs_TN.tsv.gz rna_de_TMEM_vs_TN.tsv.gz; do
  wget -q -nc https://raw.githubusercontent.com/helenhuangmath/ChromState/main/docs/tutorials/data/$f
done
zcat rna_log2_expression.tsv.gz | head -3
zcat rna_de_TEX_vs_TN.tsv.gz | head -3
```

```text
gene_id	TN	TMEM	TEX
ENSMUSG00000102269	0.8305	0.3624	1.3190
ENSMUSG00000098104	4.6937	4.1165	3.6983
gene_id	gene_name	baseMean	log2FoldChange	pvalue	padj
ENSMUSG00000102269	Gm7357	1.0813	0.86222	0.46671	0.55496
ENSMUSG00000098104	Gm6085	19.817	-0.99852	0.00051605	0.0011901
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

```bash
chromstate predict --genes run_out/genes/gene_quantification.tsv.gz \
                   --expression rna_log2_expression.tsv.gz --expression-is-log \
                   --groups groups.tsv -o predict_level
```

```text
[chromstate] expression for 16 samples
chromstate/predict.py:194: RuntimeWarning: only 1 chromosome(s): folds are 5 consecutive gene blocks per chromosome instead of whole chromosomes
  imp: StateImportance = state_importance(task, model=model, n_splits=n_splits, n_perm=n_perm,
expression level in TN_d30_r1, TN_d30_r2, TN_d30_r3, TN_d30_r4, TN_d32_r1, TN_d32_r2, TN_d32_r3, TN_d32_r4, TMEM_r1, TMEM_r2, TMEM_r3, TMEM_r4, TEX_r1, TEX_r2, TEX_r3, TEX_r4: 25,216 genes, 5 folds grouped by chromosome, model hgb. Held-out Spearman rho 0.781 (R^2 0.629) for the full quantitative representation. Best single state Quies_1 (rho 0.715); most irreplaceable state TssA (unique R^2 0.261). Associations on held-out genes, not causal effects.
[chromstate] wrote 11 files to predict_level
```

The last line before "wrote" is the summary: on genes held out from the fit, the
predicted expression correlates with the measured expression at Spearman ρ 0.78. The
warning says that, with one chromosome, the genes are held out in blocks of neighbouring
genes rather than by chromosome.

```bash
ls predict_level
```

```text
figures
gene_predictions.tsv
part_ranking.tsv
REPORT.md
representation_contrasts.tsv
representation_scores.tsv
state_importance.tsv
summary.tsv
```

### How well does chromatin predict expression?

`representation_scores.tsv` compares several descriptions of the same genes: the full
quantitative state composition that ChromState computes, simpler summaries of it, the
single most likely state (what a segmentation gives), and the raw mark signal without
any states.

The first column repeats the task, so we leave it out:

```bash
cut -f2- predict_level/representation_scores.tsv | column -t
```

```text
family               n_features  spearman  rho_lo  rho_hi  r2      n_genes
quantitative+signal  114         0.7835    0.7783  0.7888  0.6327  25216
quantitative         102         0.7808    0.7759  0.786   0.6295  25216
occupancy+intensity  60          0.7806    0.7755  0.7862  0.6292  25216
occupancy            30          0.7771    0.772   0.7823  0.6249  25216
signal               12          0.7615    0.7558  0.7672  0.6013  25216
top_state            30          0.675     0.6684  0.6811  0.531   25216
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

```bash
cut -f1-7 predict_level/state_importance.tsv | column -t
```

```text
rank  state     marginal_rho  unique_r2   unique_lo  unique_hi  direction
1     TssA      0.7063        0.2612      0.2544     0.2686     0.6257
2     Quies_1   0.7153        0.2077      0.201      0.2148     0.2487
3     Quies_2   0.6663        0.003686    0.002112   0.005263   -0.506
4     ReprPCWk  0.6553        0.002123    0.0007203  0.003496   -0.4157
5     Het_2     0.619         0.002107    0.0006776  0.003351   0.08105
6     EnhA      0.6331        0.001424    0.0001547  0.002637   0.09598
7     ReprPC    0.6151        0.0002209   -0.001111  0.001379   -0.3288
8     Het_1     0.4374        -0.0003972  -0.001287  0.0004519  -0.3222
9     Het_3     0.4833        -0.003559   -0.005113  -0.001964  -0.4043
10    Quies_3   0.6913        -0.01081    -0.01359   -0.008325  -0.4346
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

```bash
cut -f2- predict_level/part_ranking.tsv | column -t
```

```text
parts  n_features  spearman  rho_lo  rho_hi  r2       n_genes
P+B    76          0.7889    0.7838  0.7932  0.6437   25216
P+E+B  114         0.7835    0.7784  0.7886  0.6327   25216
E+B    76          0.7424    0.736   0.7481  0.5653   25216
B      38          0.7331    0.7268  0.7392  0.5743   25216
P+E    76          0.5728    0.5626  0.5823  0.3839   25216
P      38          0.5598    0.5512  0.5692  0.4035   25216
E      38          0.1482    0.1362  0.1594  -0.0656  25216
```

Promoter and gene body together (`P+B`) predict best. The body alone does better than
the promoter alone, because active marks spread into the bodies of highly expressed
genes. The surrounding window (`E`) adds nothing for expression level.

## 2. Expression change

The change task asks whether the genes whose chromatin changes between two conditions
are the ones whose expression changes. It needs a fold-change table and the two
conditions, here exhausted over naive:

```bash
chromstate predict --genes run_out/genes/gene_quantification.tsv.gz \
                   --lfc rna_de_TEX_vs_TN.tsv.gz --contrast TN,TEX \
                   --groups groups.tsv -o predict_change
```

```text
chromstate/predict.py:194: RuntimeWarning: only 1 chromosome(s): folds are 5 consecutive gene blocks per chromosome instead of whole chromosomes
  imp: StateImportance = state_importance(task, model=model, n_splits=n_splits, n_perm=n_perm,
log2 fold change TEX_r1+TEX_r2+TEX_r3+TEX_r4 vs TN_d30_r1+TN_d30_r2+TN_d30_r3+TN_d30_r4+TN_d32_r1+TN_d32_r2+TN_d32_r3+TN_d32_r4: 1,576 genes, 5 folds grouped by chromosome, model hgb. Held-out Spearman rho 0.479 (R^2 0.351) for the full quantitative representation. Best single state TssA (rho 0.411); most irreplaceable state TssA (unique R^2 0.168). Associations on held-out genes, not causal effects.
[chromstate] wrote 11 files to predict_change
```

```bash
cut -f2- predict_change/representation_scores.tsv | column -t
cut -f1-7 predict_change/state_importance.tsv | column -t
```

```text
family               n_features  spearman  rho_lo  rho_hi  r2       n_genes
quantitative+signal  114         0.5061    0.4636  0.5488  0.3788   1576
occupancy+intensity  60          0.4823    0.4403  0.5236  0.3475   1576
quantitative         102         0.4791    0.4318  0.5222  0.3512   1576
occupancy            30          0.4685    0.4197  0.5116  0.3603   1576
signal               12          0.444     0.3966  0.4924  0.2805   1576
top_state            30          0.2901    0.2448  0.3404  0.06307  1576
rank  state     marginal_rho  unique_r2  unique_lo  unique_hi  direction
1     TssA      0.4107        0.1681     0.138      0.1972     0.2879
2     Quies_3   0.3529        0.08519    0.05235    0.1199     -0.2427
3     Quies_1   0.3543        0.05511    0.03693    0.07299    0.1362
4     Quies_2   0.2838        0.03969    0.01647    0.06341    -0.1166
5     ReprPC    0.2116        0.03093    0.01198    0.0503     -0.1735
6     ReprPCWk  0.17          0.01669    0.001829   0.03209    -0.133
7     Het_1     0.05352       0.004579   -0.004445  0.01431    -0.03955
8     EnhA      0.2266        0.00139    -0.009334  0.01192    0.01997
9     Het_3     0.1215        -0.002954  -0.01163   0.004931   -0.04329
10    Het_2     0.1073        -0.004911  -0.01061   0.0005264  0.0366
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
