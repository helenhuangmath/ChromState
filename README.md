# ChromState: Decoding Epigenetic Landscapes through Quantitative Chromatin State Modeling

[![Release](https://img.shields.io/github/v/release/helenhuangmath/ChromState)](https://github.com/helenhuangmath/ChromState/releases)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Documentation and tutorials: <https://helenhuangmath.github.io/ChromState/>**

[Installation](https://helenhuangmath.github.io/ChromState/docs/INSTALL.html) ·
[Quick start](https://helenhuangmath.github.io/ChromState/docs/quickstart.html) ·
[Tutorials](https://helenhuangmath.github.io/ChromState/docs/tutorial.html) ·
[Command reference](https://helenhuangmath.github.io/ChromState/docs/subcommands_index.html) ·
[Python API](https://helenhuangmath.github.io/ChromState/docs/api/index.html) ·
[Benchmarks](https://helenhuangmath.github.io/ChromState/docs/benchmarks.html) ·
[Changelog](CHANGELOG.md)

## Introduction

Combinatorial patterns of histone modifications provide a molecular basis for distinguishing functional chromatin states and understanding how epigenetic regulation shapes gene expression, cellular identity, and cell fate. Quantitative characterization of these patterns is particularly important for uncovering dynamic regulatory changes across biological conditions.

**ChromState** is a computational framework designed to quantitatively model chromatin states and characterize regulatory transitions. It extends conventional chromatin segmentation approaches, such as [ChromHMM](https://doi.org/10.1038/nmeth.1906), by quantifying chromatin state probabilities, bivalency, and individual histone mark contributions rather than relying solely on discrete state assignments.

ChromState employs a hidden Markov model with negative binomial emissions to directly model read counts from ChIP-seq, CUT&RUN, CUT&Tag, and ATAC-seq data. Joint modeling across samples establishes consistent chromatin state definitions, while sequencing depth and spike-in normalization factors are incorporated as model offsets. This quantitative framework enables replicate-based statistical comparisons, detection of subtle changes in chromatin activity, and systematic characterization of epigenetic dynamics across cellular states and experimental conditions.

For every genomic bin, ChromState reports:

- the probability of each state, with call confidence and entropy;
- a continuous bivalency score, split into magnitude and balance;
- the contribution of each mark to the call.

From these it measures how much of a promoter, gene or any region is in each state,
tests how that changes between conditions with replicates, and ranks the states by how
well they predict gene expression. ChromState is a Python package (`chromstate`) with a
command line. An R package (`chromstatR`) wraps the core steps: loading, normalisation,
fitting, per-bin quantification, state flow, per-gene composition and state importance;
the region-level tests, `chromstate run` and `chromstate predict` are available from
Python and the command line only. ChromState reads ChromHMM's input table unchanged.

## Example results

### Define states and their changes between conditions

One model fitted to naive, memory and exhausted CD8 T cells (CUT&RUN, four marks, 16
samples): the mark level of each state, its share of the genome in every replicate, and
the change between conditions with replicate-based intervals.

![Chromatin states and their changes between CD8 T-cell conditions](docs/figures/paper/Fig3_a-d_states_and_changes.png)

### State transitions along genes and promoters

Where the states go between conditions, in naive (TN), memory (TMEM) and exhausted (TEX)
CD8 T cells. Left: the chromatin state profile of three genes, 5′ to 3′. *Tox* gains active
chromatin along much of its length in exhausted cells, *Ccr7* goes from active to
Polycomb, and *Il7r* loses most of its active gene body in exhausted cells. Right: The alluvial plot illustrates chromatin state transitions across promoter bins (TSS ± 1 kb) on example selected chromosomes, with TN positioned centrally. Each ribbon represents promoter bins transitioning between chromatin state groups, with its width proportional to the number of bins. Both figures
come from `chromstate fit` and `chromstate views`; see
[Tutorial 4](https://helenhuangmath.github.io/ChromState/docs/tutorial_views.html).

<p>
<img src="docs/figures/views/state_barcodes_Tox_Ccr7_Il7r.png" alt="Chromatin state calls along Tox, Ccr7 and Il7r in naive, memory and exhausted CD8 T cells" width="54.5%">
<img src="docs/figures/views/alluvial_promoters.png" alt="Alluvial plot of promoter state groups in memory, naive and exhausted CD8 T cells" width="43.5%">
</p>

### Benchmark: state recovery on simulated data

Recovery of known states on simulated data, against published tools run on the same
bins. The simulation draws counts from the model family ChromState fits, so read it
together with the [real-data benchmarks](https://helenhuangmath.github.io/ChromState/docs/benchmarks.html).

![State recovery on simulated data](docs/figures/paper/Fig1_a-c_state_recovery.png)

### Predicting gene expression from chromatin

Per-gene state tables (promoter and gene body) predict RNA-seq on held-out chromosomes.
**a**, Spearman correlation of the predicted and measured expression levels in CD8 T cells. **b**, **c**, How the gene is described matters most for the change
between conditions: a hard state label loses most of the information about expression
change; quantitative states keep it. The steps are in
[Tutorial 3](https://helenhuangmath.github.io/ChromState/docs/tutorial_expression.html).

<p>
<img src="docs/figures/paper/Fig4_a_predicted_vs_measured.png" alt="Predicted against measured expression in CD8 T cells on held-out chromosomes" width="25%">
<img src="docs/figures/paper/Fig4_b-c_representations.png" alt="Expression prediction from six descriptions of a gene" width="55.7%">
</p>

All figures, with full legends, are on the
[benchmarks page](https://helenhuangmath.github.io/ChromState/docs/benchmarks.html).

## Installation

ChromState needs Python 3.9 or later on Linux or macOS.

```bash
python -m pip install "chromstate[all] @ git+https://github.com/helenhuangmath/ChromState.git@v1.1"
```

Or from a clone, with pip or conda:

```bash
git clone https://github.com/helenhuangmath/ChromState.git
cd ChromState
pip install -e ".[all]"                  # or: conda env create -f environment.yml
```

`[all]` adds `pysam` (BAM input), `pyBigWig` (bigWig input), `anndata` (single cells)
and `numba` (speed). The R package is installed with `R CMD INSTALL R/chromstatR`
after the Python package. Details are in the
[installation guide](https://helenhuangmath.github.io/ChromState/docs/INSTALL.html).

## Quick start

Check the installation with the simulated end-to-end run (about 15 s):

```bash
chromstate demo -o demo_out
```

On your own data, describe the samples in a ChromHMM-style table (sample, mark, file,
optional control) and run:

```bash
# 1. choose the number of states
chromstate selectk --manifest cellmarkfiletable.txt --chrom-sizes mm10.chrom.sizes \
                   --candidates 6,8,10,12,15 -o selectk_out

# 2. fit, segment and quantify genes; compare conditions
chromstate run --manifest cellmarkfiletable.txt --chrom-sizes mm10.chrom.sizes \
               --gtf genes.gtf -k 12 \
               --groups "Naive=n1,n2;Exhausted=e1,e2" -o run_out

# 3. link states to expression
chromstate predict --genes run_out/genes/gene_quantification.tsv.gz \
                   --expression rna_tpm.tsv -o predict_out
```

The [quick start](https://helenhuangmath.github.io/ChromState/docs/quickstart.html)
explains each step and shows the same analysis in Python.

## Documentation

| | |
|---|---|
| [Tutorial 1: getting started](https://helenhuangmath.github.io/ChromState/docs/tutorial_simulation.html) | Simulated data with known states: `demo`, `selectk`, `fit`, `views`, `compare` (about a minute) |
| [Tutorial 2: CD8 T cells with replicates](https://helenhuangmath.github.io/ChromState/docs/tutorial_cd8.html) | Public CUT&RUN tracks of naive, memory and exhausted cells: `selectk` and `run`, with tests between conditions |
| [Tutorial 3: states and gene expression](https://helenhuangmath.github.io/ChromState/docs/tutorial_expression.html) | `predict` on the output of Tutorial 2: which states predict expression level and its change |
| [Tutorial 4: comparing states between conditions](https://helenhuangmath.github.io/ChromState/docs/tutorial_views.html) | `fit` on pooled tracks, then `views`: alluvial, transition, chord, gene barcode, metagene and promoter figures |
| [User guide](docs/USER_GUIDE.md) | Motivation, input data and every step of the workflow in detail |
| [Algorithm](https://helenhuangmath.github.io/ChromState/docs/algorithm.html) | The statistical model |
| [Commands](https://helenhuangmath.github.io/ChromState/docs/subcommands_index.html) · [File formats](https://helenhuangmath.github.io/ChromState/docs/fileformats_index.html) · [Python API](https://helenhuangmath.github.io/ChromState/docs/api/index.html) | Reference |
| [Benchmarks](https://helenhuangmath.github.io/ChromState/docs/benchmarks.html) · [Tool comparison](docs/tool_comparison.md) | ChromState against ChromHMM, EpiCSeg, normR, diHMM and Segway |
| [Q&A](https://helenhuangmath.github.io/ChromState/docs/qa.html) | Common questions |

## Citation

If you use ChromState in your work, please cite the software:

> Huang H. ChromState: Decoding Epigenetic Landscapes through Quantitative Chromatin State Modeling.
> <https://github.com/helenhuangmath/ChromState>

```bibtex
@software{huang_chromstate_2026,
  author  = {Huang, Hua},
  title   = {ChromState: Decoding Epigenetic Landscapes through Quantitative Chromatin State Modeling},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/helenhuangmath/ChromState}
}
```

GitHub's "Cite this repository" button gives the same reference from
[`CITATION.cff`](CITATION.cff).

## Contributing

Bug reports, feature requests and pull requests are welcome. Please use the
[issue tracker](https://github.com/helenhuangmath/ChromState/issues) for problems and
questions, and read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Author

ChromState is developed and maintained by **Hua Huang**
([@helenhuangmath](https://github.com/helenhuangmath)).

## Licence

ChromState is released under the [MIT licence](LICENSE).
