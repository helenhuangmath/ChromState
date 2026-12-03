# views

Presentation figures that compare the hard state calls of two or more conditions. The
input is the segment BED that `chromstate fit` and `chromstate run` write for each sample
(`<sample>_segments.bed`); no model is refitted.

A worked example on CD8 T cells, with every figure, is in
[Tutorial 4](tutorial_views.md).

## Examples

Every view, three conditions, the first one as the reference:

```bash
chromstate views --calls TN=Naive_segments.bed --calls TMEM=Arm_segments.bed \
                 --calls TEX=Cl13_segments.bed \
                 --gtf gencode.vM25.annotation.gtf.gz --gene-sets modules.tsv \
                 --emissions model/emissions.tsv \
                 --genes Tcf7,Sell,Ccr7,Il7r,Tox,Pdcd1,Havcr2,Lag3 --genes Tox,Ccr7,Il7r \
                 --exclude-states Quies_1 -o views_out
```

Two views only, larger type, PDF only:

```bash
chromstate views --calls A=a_segments.bed --calls B=b_segments.bed \
                 --figures alluvial,transitions --font-scale 1.2 --formats pdf -o views_out
```

## Views

| `--figures` name | File | Needs | Shows |
|---|---|---|---|
| `alluvial` | `alluvial_genome`, `alluvial_promoters` | promoters: `--gtf` | State group of every bin, reference in the middle, one condition each side |
| `transitions` | `transition_matrices` | | Reference state against the state in each other condition, log2 observed / expected; with two other conditions, their difference |
| `chord` | `chord_<scope>_<ref>_to_<target>` | | Bins that change group between the reference and `--chord-target` |
| `barcodes` | `state_barcodes[_<genes>]` | `--gtf`, `--genes` | State strip along each gene, one row per condition |
| `metagene` | `metagene_by_set` | `--gtf` | Group composition around the TSS, one column per gene set |
| `promoters` | `promoter_states_by_set` | `--gtf` | Dominant promoter group, all genes and each gene set |
| `fingerprint` | `state_fingerprint` | `--emissions` | Mark signal per state, and each state's share of the genome |

A view whose input is missing is skipped with one line that names the option it needs.

## State groups

Most views merge the states into groups. By default a state goes to the group of its
family: `TssA` to Active TSS, `TssFlnk` to TSS flank, `TssBiv` and `BivFlnk` to Bivalent,
`Enh*` to Enhancer, `Tx*` to Transcribed, `ReprPC*` to Polycomb, `Het*` and `ZNF/Rpts` to
Heterochromatin, `Quies*` to Quiescent. A label that is not a known mnemonic is its own
group. To set the grouping, the display order and the names yourself, give a table with
`--state-groups`:

```text
state      group            name
TssA       Active TSS       Active TSS
ReprPC_2   Polycomb         Polycomb, strong
ReprPC_1   Polycomb         Polycomb
```

Rows are in display order; `name` and `color` (a colour for the group) are optional.
States named in `--exclude-states` are left out of every count, which is the way to drop
a no-signal state that only marks unmappable sequence.

## Options

```{literalinclude} ../_generated/views.txt
:language: text
```

The same figures are available in Python as `chromstate.views.make_views` and the
`view_*` functions, which return matplotlib figures. Write such a figure with
`chromstate.views.save_view(fig, "name.pdf")`, which keeps the fonts of the views.
