# ChromState: Decoding Epigenetic Landscapes through Quantitative Chromatin State Modeling

Quantitative chromatin state analysis for ChIP-seq, CUT&RUN, CUT&Tag, and ATAC-seq.

[Release 1.1](https://github.com/helenhuangmath/ChromState/releases/tag/v1.1) ·
[Installation](docs/INSTALL.md) · [Quick start](docs/quickstart.md) ·
[Changelog](CHANGELOG.md)

## Introduction

Patterns of histone modifications help identify active promoters, enhancers,
and regions of repressed or bivalent chromatin.
**ChromState** quantitatively models chromatin states from combinatorial histone modifications and characterizes regulatory transitions across biological conditions.

Tools such as ChromHMM assign
one state label to each genomic bin. ChromState keeps the same idea but treats the
states as **quantities**. It fits a hidden Markov model with negative-binomial
emissions to raw read counts, and reports for every bin the probability of each state.
From those probabilities it computes how much of a promoter, gene or any region is in
each state, tests how that changes between conditions with replicates, and measures
which states predict gene expression.

ChromState takes ChIP-seq, CUT&RUN, CUT&Tag or ATAC-seq data as BAM, BED, bigWig or
peak files, in the same sample-by-mark table that ChromHMM uses.

![Chromatin states and their changes between CD8 T-cell conditions](_generated/Fig3_a-d_states_and_changes.png)

*One model fitted to naive, memory and exhausted CD8 T cells (CUT&RUN, four marks, 16
samples): mark level of each state, its share of the genome in every replicate, and the
change between conditions. More figures are on the [benchmarks page](docs/benchmarks.md).*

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
