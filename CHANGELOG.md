# Changelog

All notable changes to ChromState are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [1.2.0] - 2026-12-05

### Removed
- The external-tool comparison harness (`tools/toolbench`, `tools/run_tools.py`,
  `tools/setup`), the real-data and figure scripts in `tools/`, and the paper analysis
  scripts in `analysis/scireports2025` are no longer in the repository. They were never
  part of the installed package. `tools/` keeps the two scripts that build the tutorial
  pages.

### Added
- `chromstate run --diff/--no-diff` (`RunConfig(diff=...)`) chooses whether the
  conditions are compared. `--no-diff` describes every sample on its own and writes no
  condition differences, state tests, flows or `differential/` tables. Without either
  flag the run compares when there are two or more conditions, as before, so a
  single-sample run needs no flag.

Fixes from the 2026-12-01 debug pass (`debug_120126.txt`).

### Fixed
- Expression and fold-change tables match the genes of the annotation with or without
  the Ensembl version suffix (`ENSMUSG00000001750` and `ENSMUSG00000001750.16`).
  Before, `chromstate run --lfc/--expression` and `chromstate predict` found no gene in
  common when only one side carried versions, as with GENCODE and most DESeq2 tables,
  and skipped the expression analysis.
- `chromstate views` inferred a wrong bin size (5 bp instead of 200 bp) from segment
  files whose last segment ends at the chromosome length; the figures were right but
  took 40 times longer.
- Volcano plots of `chromstate run` label points with gene names, not Ensembl ids.
- The colour bars of the transition-matrix view no longer overlap long state names.
- `chromstate predict` writes its tables with four significant digits.
- `chromstate fit --emission negative_multinomial` no longer crashes: `quantify` leaves
  out the per-mark attribution columns for an emission without a per-mark likelihood and
  records why in `table.attrs["attribution_skipped"]`.
- `chromstate run --norm spikein` no longer fails while writing `REPORT.md`.
- `chromstate.__version__` and `chromstate --version` report the `pyproject.toml`
  version (they said 1.0.0).
- The gene-mode memory estimate of `chromstate run` counts overlapping gene windows once.
- Regions without bins (for example blacklisted promoters) no longer raise "Mean of empty
  slice" warnings; `chromstate run` saves and closes figures as it goes.
- Bad input on the command line ends in one line (`chromstate: error: ...`) and exit
  code 2 instead of a traceback; `CHROMSTATE_DEBUG=1` shows the traceback. `--groups`
  naming an unknown sample is rejected before any file is read. A repeated warning is
  printed once per command.
- The expression-ranking models (gradient boosting in `chromstate run`, `predict`,
  `fit --gtf --expression`) are fitted with one OpenMP thread when the table is small
  (fewer than 50,000 rows). On such tables one thread is faster than four, and
  the multi-threaded fit occasionally lost minutes on a busy node.
  `CHROMSTATE_MODEL_THREADS` overrides the choice (`0` = no limit).

### Changed (numbers differ from 1.1.0)
- `unique_r2` (`rank_states_for_expression`, `predict_expression`, `chromstate run`,
  `chromstate predict`) is now the mean loss of held-out R² over permutations. It used to
  take the loss of the averaged permuted predictions, which reported roughly half the
  value and depended on `n_perm`. Rankings are comparable; magnitudes are not.
- A region-level noise floor (`region_noise_floor`, `differential_report`) is compared
  with the matching statistic, the new column `region_tv` (total variation of the
  region-mean composition), not with `tv_distance`. `above_noise_floor` and
  `confident_change` can change for regions between the two. `chromstate run` uses this
  one floor for both promoter tables in `differential/`; `promoters_<a>_vs_<b>.tsv` used a
  per-bin floor before. `tv_distance` itself is unchanged, and a per-bin floor from
  `replicate_noise_floor` is still compared with it.

### Added
- `chromstate views` and `chromstate.views`: seven presentation figures that compare state
  calls between conditions (alluvial, transition matrices, chord, gene barcodes, metagene,
  promoter groups, state fingerprint), drawn from the segment BEDs with options for the
  reference condition, state grouping, gene sets, windows, type size and file format.
- The four tutorials are rewritten around the command line (`demo`, `selectk`, `fit`,
  `run`, `predict`, `views`) and run on public data: simulated reads (Tutorial 1) and
  the GEO GSE285245 bigWig tracks of CD8 T cells, per replicate (Tutorials 2 and 3) and
  pooled (Tutorial 4). Each page is built by running its source
  (`docs/tutorials/<name>.src.md`) with `tools/run_tutorial.py`, downloads included, so
  every output shown was printed by that run. The RNA tables and the list of tracks they
  use are in `docs/tutorials/data/`. The README shows the promoter alluvial plot and the
  gene barcodes of *Tox*, *Ccr7* and *Il7r* from Tutorial 4.
- `--max-restarts` on `chromstate fit` and `chromstate run` caps the number of EM
  starts. Restarting continues until the best fit is reached twice; on coverage tracks
  the starts often disagree, and the default caps (20 for `fit`, 12 for `run`) then
  decide the run time.
- `--fit-fraction` on `chromstate fit`, as on `chromstate run`.
- `chromstate predict --groups` now also maps an expression column named after a
  condition onto every sample of that condition, for RNA measured per condition.
- `chromstate.views.save_view` writes a figure returned by a `view_*` function with the
  fonts of the views.
- `NoiseFloor.level` (`"bin"` or `"region"`), column `region_tv` in region tables,
  `plot_change_volcano(effect=...)`, `chromstate.dataset.merged_window_bp`, an
  `xgboost` extra, and restart-default constants in `chromstate.model.core`.

## [1.1.0]

### Added
- Poisson, zero-inflated negative-binomial, and negative multinomial emissions,
  plus additional segmentation baselines and an algorithm benchmark.
- Gene composition and state importance from `chromstate fit`, the Python
  `chromstate.importance` module, and the R interface.
- Fused inference and count-emission kernels when Numba is available.
- Documentation site built with Sphinx (`docs/source`), with one page per subcommand,
  file formats, tutorials, benchmarks, a Q&A and an API reference, deployed to GitHub
  Pages by `.github/workflows/docs.yml`.
- Paper figures in Nature format (`tools/make_paper_figures.py`) and the helpers behind
  them: `viz.figure_mm`, `viz.panel_letter`, `viz.check_nature_style`, `viz.save_figure`.
- Real-data validation on ENCODE ChIP-seq (GM12878, K562, H1) and a replicate-level CD8
  T-cell CUT&RUN comparison, including a null contrast between two batches.
- Project files: `CITATION.cff`, `environment.yml`, issue and pull-request templates, and a release workflow.
- `fast` extra (`pip install "chromstate[fast]"`) that installs Numba.

## [1.0.0]

### Changed
- Version raised to 1.0.0; package metadata now lists project URLs and supported Python
  versions.

### Changed (statistics)
- Region × state tests, the per-region test and the ANOVA now use the empirical logit of
  the region's own bin count instead of a logit clipped at 1e-4, take the variance prior
  from the tested regions only, and skip states below half a bin in every group. This
  removes the flat ceiling in volcano plots and the pile-up of p-values at 1. Numbers
  from differential analyses run before this change will shift when rerun.
- The ANOVA plot shows the largest difference between conditions against q, and the
  region × state heatmap shows the change in share.
- Figures no longer carry explanatory subtitles (`viz.SHOW_SUBTITLES`).
- `simulate(perturbation={"sample_dose": ...})` gives a treated sample a weaker response.

### Fixed
- `quantify.py` used `Sequence` without importing it.
- All lint errors in `src` and `tests`.

## [0.3.0]

### Added
- States defined from given marks (`StateDefinitions`, `--states`, `--anchor`).
- Region × state statistics (`differential_report`): moderated t-tests, ANOVA for three
  or more conditions, region-level noise floor.
- Expression prediction and state ranking (`chromstate predict`, `predict_expression`).
- Single-cell module (`chromstate.sc`): metacells, pseudobulk, bulk-to-single-cell
  state transfer.

## [0.2.0]

### Added
- `chromstate run`: fit at 200 bp, score every 10 bp, gene-level and genome-wide modes,
  promoter / distal / body quantification, condition comparison, alluvial plots.
- Harness for running external segmentation tools (`tools/toolbench`): ChromHMM,
  EpiCSeg, normR, diHMM, Segway.

## [0.1.0]

### Added
- Negative-binomial HMM on raw counts with posterior-based quantification, bivalency
  scoring, mark attribution, temperature calibration, and the R interface `chromstatR`.
