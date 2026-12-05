# ChromState

Decoding Epigenetic Landscapes through Quantitative Chromatin State Modeling. Quantitative chromatin state analysis for ChIP-seq, CUT&RUN, CUT&Tag, and ATAC-seq.

[Release 1.1](https://github.com/helenhuangmath/ChromState/releases/tag/v1.1) ·
[Installation](docs/INSTALL.md) · [Quick start](docs/quickstart.md) ·
[Changelog](CHANGELOG.md)

## Introduction

```{include} ../../README.md
:start-after: "## Introduction"
:end-before: "## Example results"
```

## Example results

### Define states and their changes between conditions

One model fitted to naive, memory and exhausted CD8 T cells (CUT&RUN, four marks, 16
samples): the mark level of each state, its share of the genome in every replicate, and
the change between conditions with replicate-based intervals.

![Chromatin states and their changes between CD8 T-cell conditions](_generated/Fig3_a-d_states_and_changes.png)

### State transitions along genes and promoters

Where the states go between conditions, in naive (TN), memory (TMEM) and exhausted (TEX)
CD8 T cells. Left: the chromatin state profile of three genes, 5′ to 3′. *Tox* gains active
chromatin along much of its length in exhausted cells, *Ccr7* goes from active to
Polycomb, and *Il7r* loses most of its active gene body in exhausted cells. Right: The alluvial plot illustrates chromatin state transitions across promoter bins (TSS ± 1 kb) on example selected chromosomes, with TN positioned centrally. Each ribbon represents promoter bins transitioning between chromatin state groups, with its width proportional to the number of bins. Both figures
come from `chromstate fit` and `chromstate views`; see
[Tutorial 4](docs/tutorial_views.md).

```{image} ../figures/views/state_barcodes_Tox_Ccr7_Il7r.png
:alt: Chromatin state calls along Tox, Ccr7 and Il7r in naive, memory and exhausted CD8 T cells
:width: 54.5%
```
```{image} ../figures/views/alluvial_promoters.png
:alt: Alluvial plot of promoter state groups in memory, naive and exhausted CD8 T cells
:width: 43.5%
```

### Benchmark: state recovery on simulated data

Recovery of known states on simulated data, against published tools run on the same
bins. The simulation draws counts from the model family ChromState fits, so read it
together with the [real-data benchmarks](docs/benchmarks.md).

![State recovery on simulated data](_generated/Fig1_a-c_state_recovery.png)

### Predicting gene expression from chromatin

Per-gene state tables (promoter and gene body) predict RNA-seq on held-out chromosomes.
**a**, Spearman correlation of the predicted and measured expression levels in CD8 T cells. **b**, **c**, How the gene is described matters most for the change
between conditions: a hard state label loses most of the information about expression
change; quantitative states keep it. The steps are in
[Tutorial 3](docs/tutorial_expression.md).

```{image} _generated/Fig4_a_predicted_vs_measured.png
:alt: Predicted against measured expression in CD8 T cells on held-out chromosomes
:width: 25%
```
```{image} _generated/Fig4_b-c_representations.png
:alt: Expression prediction from six descriptions of a gene
:width: 55.7%
```

All figures, with full legends, are on the
[benchmarks page](docs/benchmarks.md).

## Start here

| Goal | Documentation |
|---|---|
| Install Python or set up the R interface | [Installation](docs/INSTALL.md) |
| Fit a model and inspect a result | [Quick start](docs/quickstart.md) |
| Run a worked analysis | [Tutorials](docs/tutorial.md) |
| Read the whole workflow in detail | [User guide](docs/user_guide.md) |
| Look up command flags or table columns | [Command reference](docs/subcommands_index.md) · [File formats](docs/fileformats_index.md) |
| Use ChromState from Python | [API reference](docs/api/index.md) |
| Compare methods and datasets | [Benchmarks](docs/benchmarks.md) |

### Try the demo

With ChromState installed, run the simulated workflow to generate a segmentation,
quantification tables, and plots.

```bash
chromstate demo -o demo_out
```

## What’s in 1.1

- Poisson, zero-inflated negative-binomial, and negative multinomial emission models.
- Gene-level state importance through [`chromstate fit`](docs/fit.md),
  the [Python API](docs/api/index.md), and the R interface.
- Expanded model benchmarks and validation on ENCODE ChIP-seq and CD8 T-cell CUT&RUN.

## Support

Report bugs or request features in the
[GitHub issue tracker](https://github.com/helenhuangmath/ChromState/issues).

## Citation

If you use ChromState, please cite the software:

> Huang H. ChromState: Decoding Epigenetic Landscapes through Quantitative Chromatin State Modeling. Version 1.1.0 (2026).
> https://github.com/helenhuangmath/ChromState

```bibtex
@software{huang_chromstate_2026,
  author  = {Huang, Hua},
  title   = {ChromState: Decoding Epigenetic Landscapes through Quantitative Chromatin State Modeling},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/helenhuangmath/ChromState}
}
```

## Contributing

Bug reports, feature requests and pull requests are welcome. See
[Contributing](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md).

## Author

ChromState is developed and maintained by Hua Huang
([@helenhuangmath](https://github.com/helenhuangmath)). It is released under the MIT
licence.

```{toctree}
:maxdepth: 2
:hidden:

docs/INSTALL
docs/quickstart
docs/user_guide
docs/algorithm
docs/subcommands_index
docs/fileformats_index
docs/tutorial
docs/benchmarks
docs/qa
CHANGELOG
CONTRIBUTING
CODE_OF_CONDUCT
docs/api/index
```
