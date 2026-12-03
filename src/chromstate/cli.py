"""Command line interface.

    chromstate fit      --manifest cellmarkfiletable.txt --chrom-sizes hg38.sizes -k 12 -o out/
    chromstate selectk  --manifest ... --chrom-sizes ... --candidates 6,8,10,12,15
    chromstate compare  --out benchmark/
    chromstate demo     --out demo/
    chromstate export-chromhmm --manifest ... --chrom-sizes ... -o binarized/
    chromstate run      --manifest ... --chrom-sizes ... --gtf genes.gtf --mode gene \
                        --resolution 10 --fit-bin-size 200 -k 10 --groups "A=a1,a2;B=b1,b2" -o run/
    chromstate views    --calls TN=tn_segments.bed --calls TEX=tex_segments.bed --gtf genes.gtf \
                        --emissions emissions.tsv --genes Tcf7,Tox,Pdcd1 -o views/
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

import pandas as pd


def _add_input_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--manifest", required=True,
                   help="ChromHMM-style cellmarkfiletable: sample<TAB>mark<TAB>file[<TAB>control]")
    p.add_argument("--chrom-sizes", required=True, help="two-column chrom<TAB>size file")
    p.add_argument("--bin-size", type=int, default=200, help="bin width in bp (default 200)")
    p.add_argument("--chroms", default=None, help="comma-separated subset of chromosomes")
    p.add_argument("--blacklist", default=None, help="BED of regions to exclude")
    p.add_argument("--norm", default="median_ratio",
                   choices=["median_ratio", "depth", "spikein", "none"],
                   help="normalisation method (default median_ratio)")
    p.add_argument("--spikein", default=None,
                   help="TSV sample<TAB>mark<TAB>spikein_reads, required for --norm spikein")


def _load(args) -> "object":
    import chromstate as cs
    from chromstate.genome import BinSet, Genome

    genome = Genome.from_file(args.chrom_sizes)
    chroms = args.chroms.split(",") if args.chroms else None
    binset = BinSet.from_genome(genome, bin_size=args.bin_size, chroms=chroms)
    entries = cs.read_manifest(args.manifest)

    blacklist = cs.read_bed_regions(args.blacklist) if args.blacklist else None
    print(f"[chromstate] {len(entries)} input files, {len(binset):,} bins", file=sys.stderr)
    ds = cs.build_dataset(entries, binset, blacklist=blacklist)
    print(f"[chromstate] matrix {ds.X.shape[0]:,} x {ds.X.shape[1]} "
          f"({len(ds.samples)} samples)", file=sys.stderr)

    spikein = None
    if args.norm == "spikein":
        if not args.spikein:
            raise SystemExit("--norm spikein requires --spikein <file>")
        tab = pd.read_csv(args.spikein, sep="\t", header=None,
                          names=["sample", "mark", "reads"])
        spikein = {(r["sample"], r["mark"]): float(r["reads"]) for _, r in tab.iterrows()}
    if args.norm != "none":
        cs.normalize(ds, method=args.norm, spikein=spikein)
        if "norm_warning" in ds.meta:
            print(f"[chromstate] WARNING: {ds.meta['norm_warning']}", file=sys.stderr)
    return ds


def _max_restarts(args) -> int:
    """``--max-restarts``, never below ``--restarts``; without it, the command's default cap."""
    from chromstate.model.core import DEFAULT_MAX_RESTARTS

    cap = getattr(args, "max_restarts", None)
    if cap is None:
        return DEFAULT_MAX_RESTARTS
    if cap < 1:
        raise ValueError("--max-restarts must be at least 1")
    return max(cap, args.restarts)


def cmd_fit(args) -> int:
    import chromstate as cs
    from chromstate import viz

    ds = _load(args)
    print(f"[chromstate] fitting K={args.n_states} ({args.emission}) …", file=sys.stderr)
    definitions = None
    if getattr(args, "states", None):
        definitions = (cs.StateDefinitions.default(ds.marks) if args.states == "default"
                       else cs.StateDefinitions.from_file(args.states, ds.marks))
        print(f"[chromstate] {len(definitions)} defined states ({args.anchor}): "
              f"{', '.join(definitions.states)}", file=sys.stderr)
    seg = cs.fit(ds, n_states=args.n_states, emission=args.emission,
                 n_restarts=args.restarts, max_restarts=_max_restarts(args), seed=args.seed,
                 fit_fraction=args.fit_fraction, verbose=args.verbose,
                 definitions=definitions, anchor=getattr(args, "anchor", "seed"))
    print(f"[chromstate] loglik {seg.loglik:,.1f}  converged={seg.meta['converged']} "
          f"restart spread {seg.meta['restart_spread']:,.1f}", file=sys.stderr)

    os.makedirs(args.out, exist_ok=True)
    seg.emission_frame().to_csv(os.path.join(args.out, "emissions.tsv"), sep="\t")
    seg.transition_frame().to_csv(os.path.join(args.out, "transitions.tsv"), sep="\t")
    seg.state_table().to_csv(os.path.join(args.out, "states.tsv"), sep="\t", index=False)
    seg.sample_state_matrix().to_csv(os.path.join(args.out, "occupancy.tsv"), sep="\t")

    for sample in ds.samples:
        seg.to_bed(sample).to_csv(
            os.path.join(args.out, f"{sample}_segments.bed"),
            sep="\t", header=False, index=False,
        )

    table = cs.quantify(seg)
    table.to_csv(os.path.join(args.out, "quantification.tsv.gz"), sep="\t", index=False)
    cs.summarize(table).to_csv(os.path.join(args.out, "summary.tsv"), sep="\t")

    if getattr(args, "gtf", None):
        _genes_and_importance(args, seg, ds)

    if not args.no_figures:
        figs = {
            "emissions": viz.plot_emission_heatmap(seg),
            "transitions": viz.plot_transition_heatmap(seg),
            "coverage": viz.plot_state_coverage(seg, palette=args.palette),
            "confidence": viz.plot_confidence(table),
            "track": viz.plot_segmentation_track(seg, palette=args.palette),
        }
        if "attribution_skipped" in table.attrs:
            print("[chromstate] mark attribution skipped: this emission has no per-mark "
                  "log-likelihood", file=sys.stderr)
        else:
            figs["attribution"] = viz.plot_attribution(cs.state_mark_importance(seg))
        if "bivalency_score" in table.columns:
            figs["bivalency"] = viz.plot_bivalency(table, sample=ds.samples[0])
        if len(ds.samples) > 1:
            a, b = ds.samples[0], ds.samples[1]
            figs["state_flow"] = viz.plot_state_flow(cs.state_flow(seg, a, b), a, b)
            figs["occupancy"] = viz.plot_occupancy_change(cs.occupancy_change(seg))
        paths = viz.save_all(figs, os.path.join(args.out, "figures"))
        print(f"[chromstate] wrote {len(paths)} figures", file=sys.stderr)

    print(f"[chromstate] done -> {args.out}", file=sys.stderr)
    return 0


def _genes_and_importance(args, seg, ds) -> None:
    """Gene-level state composition and, with expression, per-state importance tables."""
    import chromstate as cs

    features = cs.FeatureSet.from_gtf(args.gtf)
    gs = cs.gene_state_matrix(seg, features, part=args.gene_part)
    gs.to_csv(os.path.join(args.out, f"gene_states_{args.gene_part}.tsv.gz"), sep="\t", index=False)
    print(f"[chromstate] wrote state composition for {gs['gene_id'].nunique()} genes "
          f"({args.gene_part})", file=sys.stderr)
    if not getattr(args, "expression", None):
        return
    expr = cs.read_expression(args.expression)
    chrom = features.table.set_index("gene_id")["chrom"]
    if args.log_expression:
        import numpy as np

        for col in expr.columns:
            if col != "gene_id":
                expr[col] = np.log2(expr[col].astype(float) + 1.0)
    for sample in ds.samples:
        if sample not in expr.columns:
            print(f"[chromstate] expression table has no column {sample!r}; skipped", file=sys.stderr)
            continue
        one = gs.loc[gs["sample"] == sample]
        res = cs.composition_state_importance(one, expr.set_index("gene_id")[sample], groups=chrom,
                                  model=args.importance_model, seed=args.seed)
        path = os.path.join(args.out, f"state_importance_{sample}.tsv")
        res.table.to_csv(path, sep="\t", index=False)
        print(f"[chromstate] {sample}: out-of-fold Spearman {res.cv_spearman:.3f}; "
              f"top state {res.table.iloc[0]['state']} -> {path}", file=sys.stderr)
        with open(os.path.join(args.out, f"state_importance_{sample}.txt"), "w") as fh:
            fh.write(res.note + "\n")


def cmd_selectk(args) -> int:
    import chromstate as cs
    from chromstate import viz

    ds = _load(args)
    cands = [int(x) for x in args.candidates.split(",")]
    table = cs.select_n_states(ds, candidates=cands, emission=args.emission,
                               seed=args.seed, verbose=True)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, "model_selection.tsv"), sep="\t", index=False)
    viz.save_all({"model_selection": viz.plot_model_selection(table)}, args.out)
    best = int(table.loc[table["heldout_loglik_per_bin"].idxmax(), "n_states"])
    print(table.to_string(index=False))
    print(f"\n[chromstate] best K by held-out likelihood: {best}", file=sys.stderr)
    return 0


def cmd_compare(args) -> int:
    from chromstate import viz
    from chromstate.benchmark.run import run_full_benchmark

    os.makedirs(args.out, exist_ok=True)
    print(f"[chromstate] running benchmark (n_bins={args.n_bins}) …", file=sys.stderr)
    results = run_full_benchmark(n_bins=args.n_bins, seed=args.seed, n_restarts=args.restarts)
    for name, table in results.items():
        table.to_csv(os.path.join(args.out, f"{name}.tsv"), sep="\t", index=False)
        print(f"\n=== {name} ===")
        print(table.round(3).to_string(index=False))

    figs = {
        "method_comparison": viz.plot_method_comparison(results["methods"]),
        "normalization": viz.plot_normalization_experiment(results["normalization"]),
        "binarization": viz.plot_binarization_loss(results["binarization"]),
    }
    viz.save_all(figs, os.path.join(args.out, "figures"))
    print(f"\n[chromstate] done -> {args.out}", file=sys.stderr)
    return 0


def cmd_demo(args) -> int:
    from chromstate.demo import run_demo

    run_demo(args.out, n_bins=args.n_bins, seed=args.seed)
    return 0


def cmd_export_chromhmm(args) -> int:
    from chromstate.benchmark.baselines import export_for_chromhmm

    ds = _load(args)
    paths = export_for_chromhmm(ds, args.out)
    print(f"[chromstate] wrote {len(paths)} binarised files to {args.out}", file=sys.stderr)
    print("[chromstate] run real ChromHMM with:", file=sys.stderr)
    print(f"  java -mx4000M -jar ChromHMM.jar LearnModel {args.out} chromhmm_out "
          f"{args.n_states} <assembly>", file=sys.stderr)
    return 0


def cmd_run(args) -> int:
    import chromstate as cs
    from chromstate.pipeline import parse_groups, read_expression_matrix
    from chromstate.regions import RegionScheme

    scheme = RegionScheme(promoter_upstream=args.promoter_upstream,
                          promoter_downstream=args.promoter_downstream,
                          regulatory_flank=args.flank)
    cfg = cs.RunConfig(
        mode=args.mode, resolution=args.resolution, fit_bin_size=args.fit_bin_size,
        n_states=args.n_states, n_fit_states=args.fit_states, scheme=scheme, norm=args.norm,
        emission=args.emission, n_restarts=args.restarts, fit_fraction=args.fit_fraction,
        **({} if args.max_restarts is None else {"max_restarts": _max_restarts(args)}),
        seed=args.seed, tracks=args.tracks, write_scores=None if not args.no_scores else False,
        figures=not args.no_figures, diff=args.diff, palette=args.palette, smooth_bp=args.smooth_bp, verbose=True,
    )
    features = None
    if args.gtf:
        features = cs.FeatureSet.from_gtf(args.gtf)
    elif args.genes_bed:
        features = cs.FeatureSet.from_bed(args.genes_bed)
    if cfg.mode == "gene" and features is None:
        raise SystemExit("--mode gene needs --gtf or --genes-bed")
    chroms = args.chroms.split(",") if args.chroms else None
    if args.norm == "spikein":
        if not args.spikein:
            raise SystemExit("--norm spikein requires --spikein <file>")
        tab = pd.read_csv(args.spikein, sep="\t", header=None, names=["sample", "mark", "reads"])
        cfg.spikein = {(r["sample"], r["mark"]): float(r["reads"]) for _, r in tab.iterrows()}
    from chromstate.dataset import estimate_memory
    from chromstate.genome import Genome

    genome = Genome.from_file(args.chrom_sizes)
    entries = cs.read_manifest(args.manifest)
    manifest_samples = {e.sample for e in entries}
    n_samples = len(manifest_samples)
    n_marks = len({e.mark for e in entries})
    n_conditions = len(parse_groups(args.groups) or manifest_samples)  # before any file is read
    if args.diff and n_conditions < 2:
        raise SystemExit(f"--diff needs two or more conditions, found {n_conditions}; "
                         "add samples or --groups, or drop --diff")
    if args.diff is False and args.lfc:
        raise SystemExit("--lfc compares two conditions, so it cannot be used with --no-diff")
    for cond, reps in (parse_groups(args.groups) or {}).items():
        for s in reps:
            if s not in manifest_samples:
                raise SystemExit(f"--groups: condition {cond!r} names unknown sample {s!r}; "
                                 f"samples are {sorted(manifest_samples)}")
    span = None
    if features is not None and cfg.mode == "gene":
        from chromstate.dataset import merged_window_bp

        # overlapping gene windows are tiled once, so they are counted once here too
        span = merged_window_bp(scheme.regulatory(features), genome.sizes, chroms)
    genome_bp = sum(size for c, size in genome.sizes.items() if chroms is None or c in chroms)
    est = estimate_memory(genome_bp, cfg.resolution, n_samples, n_marks,
                          cfg.n_states, mode=cfg.mode, gene_window_bp=span)
    print(f"[chromstate] {est['bins_per_sample']:,.0f} bins per sample at {cfg.resolution} bp; "
          f"in-memory run needs about {est['in_memory_total_gb']:.1f} GB "
          f"(counts {est['counts_gb']:.1f}, size factors {est['size_factors_gb']:.1f}, "
          f"scores {est['posterior_float32_gb']:.1f}); streaming peak about "
          f"{est['streaming_peak_gb']:.1f} GB", file=sys.stderr)
    if cfg.mode == "genome" and not args.stream and est["in_memory_total_gb"] > 32:
        print("[chromstate] hint: add --stream, or raise --resolution to 50", file=sys.stderr)
    groups = parse_groups(args.groups)
    if args.stream:
        if cfg.mode != "genome":
            raise SystemExit("--stream is for --mode genome")
        cs.run_genome_streaming(args.manifest, args.chrom_sizes, args.out, cfg, chroms=chroms,
                                blacklist=args.blacklist, groups=groups)
        return 0
    fine = cs.build_fine_dataset(args.manifest, args.chrom_sizes, cfg, features=features,
                                 blacklist=args.blacklist, chroms=chroms)
    expression = read_expression_matrix(args.expression, log=not args.expression_is_log) \
        if args.expression else None
    lfc = contrast = None
    if args.lfc:
        from chromstate.pipeline import read_lfc

        if not args.contrast or len(args.contrast.split(",")) != 2:
            raise SystemExit("--lfc needs --contrast A,B naming two conditions from --groups")
        contrast = tuple(c.strip() for c in args.contrast.split(","))
        if groups is None or any(c not in groups for c in contrast):
            raise SystemExit(f"--contrast {contrast} must name conditions defined by --groups")
        lfc = read_lfc(args.lfc)
    cs.run_pipeline(fine, args.out, cfg, features=features, groups=groups, expression=expression,
                    lfc=lfc, contrast=contrast)
    return 0


def _expression_per_sample(expression, groups, samples):
    """Give every chromatin sample the expression column of its condition.

    With ``--groups``, an expression column named after a condition (one RNA profile per
    condition, for example the mean of the RNA replicates) is used for each sample of that
    condition. Columns that are already sample names are kept as they are.
    """
    cols = {}
    for name in expression.columns:
        if name in samples:
            cols[name] = expression[name]
        elif name in groups:
            for s in groups[name]:
                if s in samples and s not in cols:
                    cols[s] = expression[name]
    if not cols:
        raise ValueError("no expression column is a sample of the gene table or a condition of --groups")
    out = pd.DataFrame(cols)
    print(f"[chromstate] expression for {len(cols)} samples", file=sys.stderr)
    return out


def cmd_predict(args) -> int:
    import chromstate as cs
    from chromstate.pipeline import parse_groups, read_expression_matrix, read_lfc
    from chromstate.regulation import make_model

    make_model(args.model, args.seed)  # an optional dependency that is missing fails here, not after the work
    gene_q = pd.read_csv(args.genes, sep="\t")
    expression = lfc = contrast = None
    groups = parse_groups(args.groups) if args.groups else None
    if args.lfc:
        if not args.contrast or len(args.contrast.split(",")) != 2:
            raise SystemExit("--lfc needs --contrast A,B (B over A)")
        a, b = [c.strip() for c in args.contrast.split(",")]
        if groups is not None:
            ga, gb = groups.get(a, [a]), groups.get(b, [b])
        else:
            ga, gb = [a], [b]
        lfc = read_lfc(args.lfc)
        contrast = (ga, gb)
    elif args.expression:
        expression = read_expression_matrix(args.expression, log=not args.expression_is_log)
        if groups is not None:
            expression = _expression_per_sample(expression, groups, set(gene_q["sample"]))
    else:
        raise SystemExit("give --expression (level task) or --lfc with --contrast (change task)")
    res = cs.predict_expression(gene_q, expression=expression, lfc=lfc, contrast=contrast,
                                model=args.model, n_splits=args.folds, seed=args.seed,
                                parts=not args.no_parts)
    files = res.write(args.out, figures=not args.no_figures, palette=args.palette)
    print(res.note)
    print(f"[chromstate] wrote {len(files)} files to {args.out}")
    return 0


def cmd_views(args) -> int:
    from chromstate import views

    calls = {}
    for item in args.calls:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--calls takes NAME=FILE, got {item!r}")
        if name in calls:
            raise ValueError(f"--calls names the condition {name!r} twice")
        calls[name] = path
    figures = views.FIGURES if args.figures == "all" else [f.strip() for f in args.figures.split(",") if f.strip()]
    figures = [f for f in figures if f not in {s.strip() for s in args.skip.split(",")}]
    gene_lists = []
    for item in args.genes or []:
        if os.path.exists(item):
            with open(item) as fh:
                gene_lists.append([ln.split()[0] for ln in fh if ln.strip()])
        else:
            gene_lists.append([g.strip() for g in item.split(",") if g.strip()])
    views.make_views(
        calls, args.out, reference=args.reference, figures=figures, gtf=args.gtf or args.genes_bed,
        gene_type=args.gene_type, gene_sets=args.gene_sets, barcode_genes=gene_lists,
        emissions=args.emissions, state_labels=args.state_labels, state_groups=args.state_groups,
        exclude_states=[s.strip() for s in args.exclude_states.split(",") if s.strip()],
        bin_size=args.bin_size, chroms=args.chroms.split(",") if args.chroms else None,
        promoter_window=args.promoter_window, metagene_window=args.metagene_window,
        gene_flank=args.gene_flank, barcode_columns=args.barcode_columns,
        chord_target=args.chord_target, chord_scope=args.chord_scope, font_scale=args.font_scale,
        formats=[f.strip() for f in args.formats.split(",") if f.strip()], dpi=args.dpi, prefix=args.prefix,
        log=lambda m: print(f"[chromstate] {m}"),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from chromstate.model.core import (
        CLI_RESTARTS,
        DEFAULT_MAX_RESTARTS,
        DEFAULT_RESTARTS,
        RUN_MAX_RESTARTS,
    )

    p = argparse.ArgumentParser(
        prog="chromstate",
        description="Quantitative chromatin state analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--version", action="store_true", help="print version and exit")
    sub = p.add_subparsers(dest="command")

    f = sub.add_parser("fit", help="fit a model and write states, scores, and figures")
    _add_input_args(f)
    f.add_argument("-k", "--n-states", type=int, default=10)
    f.add_argument("--emission", default="auto", choices=["auto", "nb", "zinb", "poisson", "negative_multinomial", "gaussian", "bernoulli"])
    f.add_argument("--gtf", help="gene annotation (GTF); writes per-gene state composition. The "
                                 "promoter here is TSS +/- 2 kb (chromstate run uses +/- 1 kb, "
                                 "set by --promoter-upstream/--promoter-downstream)")
    f.add_argument("--expression", help="gene x sample expression table (gene_id + one column per sample); with --gtf, writes per-state importance for expression")
    f.add_argument("--gene-part", default="promoter", choices=["promoter", "body"])
    f.add_argument("--importance-model", default="ridge", choices=["ridge", "gbm"])
    f.add_argument("--no-log-expression", dest="log_expression", action="store_false", help="expression is already on a log scale")
    f.add_argument("--restarts", type=int, default=CLI_RESTARTS,
                   help=f"minimum EM starts (default {CLI_RESTARTS}; the Python API default is "
                        f"{DEFAULT_RESTARTS}); restarting continues until the best fit is reached "
                        f"twice, at most {DEFAULT_MAX_RESTARTS} starts")
    f.add_argument("--max-restarts", type=int, default=None,
                   help=f"at most this many EM starts (default {DEFAULT_MAX_RESTARTS}); lower it to "
                        "bound the run time when restarts keep finding different optima")
    f.add_argument("--fit-fraction", type=float, default=None,
                   help="estimate the model on this fraction of the genome (0-1), in blocks, then "
                        "call states on all of it; a faster fit on large inputs")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--states", default=None,
                   help="state definitions file (TSV or 'State: mark+ mark- ...' lines); "
                        "'default' uses the Roadmap-style vocabulary for the marks present")
    f.add_argument("--anchor", default="seed", choices=["seed", "fixed"],
                   help="with --states: seed EM from the definitions, or pin the defined marks")
    f.add_argument("--palette", default="scirep2025", choices=["scirep2025", "nature", "roadmap", "cvd"])
    f.add_argument("--no-figures", action="store_true")
    f.add_argument("--verbose", action="store_true")
    f.add_argument("-o", "--out", default="chromstate_out")
    f.set_defaults(func=cmd_fit)

    s = sub.add_parser("selectk", help="choose the number of states by held-out likelihood")
    _add_input_args(s)
    s.add_argument("--candidates", default="4,6,8,10,12,15,18")
    s.add_argument("--emission", default="auto", choices=["auto", "nb", "zinb", "poisson", "negative_multinomial", "gaussian", "bernoulli"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("-o", "--out", default="chromstate_out")
    s.set_defaults(func=cmd_selectk)

    c = sub.add_parser("compare", help="benchmark ChromState against competing methods")
    c.add_argument("--n-bins", type=int, default=4000)
    c.add_argument("--restarts", type=int, default=CLI_RESTARTS,
                   help=f"EM starts per method (default {CLI_RESTARTS})")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("-o", "--out", default="benchmark_out")
    c.set_defaults(func=cmd_compare)

    d = sub.add_parser("demo", help="run the full simulated demo end to end")
    d.add_argument("--n-bins", type=int, default=3000)
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("-o", "--out", default="demo_out")
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser("export-chromhmm", help="write ChromHMM-format binarised input")
    _add_input_args(e)
    e.add_argument("-k", "--n-states", type=int, default=10)
    e.add_argument("-o", "--out", default="binarized")
    e.set_defaults(func=cmd_export_chromhmm)

    r = sub.add_parser("run", help="fit at 200 bp, score every 10 bp, summarise, compare, link genes")
    _add_input_args(r)
    r.add_argument("--mode", default="gene", choices=["gene", "genome"],
                   help="gene: tile each gene +/- flank; genome: tile every chromosome (default gene)")
    r.add_argument("--resolution", type=int, default=10, help="scoring resolution in bp (default 10)")
    r.add_argument("--fit-bin-size", type=int, default=200,
                   help="bin width the model is fitted at; a multiple of --resolution (default 200)")
    r.add_argument("-k", "--n-states", type=int, default=10, help="final number of states")
    r.add_argument("--fit-states", type=int, default=None,
                   help="fit this many states and collapse to -k (default: fit -k directly)")
    r.add_argument("--gtf", default=None, help="gene annotation (GTF/GFF, gene records)")
    r.add_argument("--genes-bed", default=None, help="gene annotation as BED6")
    r.add_argument("--promoter-upstream", type=int, default=1000,
                   help="promoter: bp upstream of the TSS (default 1000; chromstate fit --gtf "
                        "uses 2000)")
    r.add_argument("--promoter-downstream", type=int, default=1000,
                   help="promoter: bp downstream of the TSS (default 1000; chromstate fit --gtf "
                        "uses 2000)")
    r.add_argument("--flank", type=int, default=50_000,
                   help="regulatory window: gene +/- this many bp (default 50000)")
    r.add_argument("--groups", default=None,
                   help='conditions: "A=s1,s2;B=s3,s4" or a sample<TAB>condition file')
    r.add_argument("--diff", action=argparse.BooleanOptionalAction, default=None,
                   help="compare the conditions. Default: compare when there are two or more "
                        "conditions. --no-diff describes every sample on its own and skips the "
                        "comparison; --diff stops with an error when there is nothing to compare")
    r.add_argument("--expression", default=None,
                   help="genes x samples TSV (gene_id + one column per sample)")
    r.add_argument("--expression-is-log", action="store_true",
                   help="the expression table is already on a log scale")
    r.add_argument("--lfc", default=None,
                   help="per-gene log2 fold change (gene_id<TAB>log2fc, or a DESeq2/edgeR table "
                        "with a log2FoldChange/logFC column) for the expression-change task")
    r.add_argument("--contrast", default=None,
                   help="the two conditions --lfc compares, as 'A,B' (B over A); names from --groups")
    r.add_argument("--emission", default="auto", choices=["auto", "nb", "gaussian", "bernoulli"],
                   help="auto: negative binomial for read input, Gaussian for peak or bigWig input. "
                        "zinb, poisson and negative_multinomial (chromstate fit) are not offered "
                        "here: they cannot be rescaled to the scoring resolution")
    r.add_argument("--restarts", type=int, default=CLI_RESTARTS,
                   help=f"minimum EM starts (default {CLI_RESTARTS}); restarting continues until the "
                        f"best fit is reached twice, at most {RUN_MAX_RESTARTS} starts")
    r.add_argument("--max-restarts", type=int, default=None,
                   help=f"at most this many EM starts (default {RUN_MAX_RESTARTS}); lower it to bound "
                        "the run time when restarts keep finding different optima")
    r.add_argument("--fit-fraction", type=float, default=None,
                   help="fit the model on this fraction of the bins (0-1), then score all of them; "
                        "a faster fit on large inputs")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--stream", action="store_true",
                   help="genome mode: one chromosome in memory at a time, scores to a uint8 tensor on disk")
    r.add_argument("--smooth-bp", type=int, default=0,
                   help="reassign hard-call segments shorter than this to a neighbouring state (0 = off)")
    r.add_argument("--tracks", action="store_true", help="write a bedGraph score track per sample and state")
    r.add_argument("--no-scores", action="store_true", help="skip the per-bin score table")
    r.add_argument("--no-figures", action="store_true")
    r.add_argument("--palette", default="scirep2025", choices=["scirep2025", "nature", "roadmap", "cvd"])
    r.add_argument("-o", "--out", default="chromstate_run")
    r.set_defaults(func=cmd_run)

    q = sub.add_parser("predict", help="predict expression from per-gene state tables; rank states")
    q.add_argument("--genes", required=True,
                   help="gene_quantification table (genes/gene_quantification.tsv.gz from `chromstate run`)")
    q.add_argument("--expression", default=None,
                   help="genes x samples TSV for the expression-level task; with --groups, a column "
                        "may instead be named after a condition and is then used for each of its samples")
    q.add_argument("--expression-is-log", action="store_true")
    q.add_argument("--lfc", default=None, help="per-gene log2 fold change (or DESeq2/edgeR table)")
    q.add_argument("--contrast", default=None, help="'A,B' (B over A): samples or --groups conditions")
    q.add_argument("--groups", default=None,
                   help='conditions: "A=s1,s2;B=s3,s4" or a sample<TAB>condition file; names the '
                        "--contrast conditions and the condition columns of --expression")
    q.add_argument("--model", default="hgb", choices=["hgb", "xgboost", "ridge"],
                   help="hgb: gradient boosting (default); ridge: linear reference; xgboost needs "
                        "the optional xgboost package (pip install chromstate[xgboost])")
    q.add_argument("--folds", type=int, default=5)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--no-parts", action="store_true", help="skip the promoter/enhancer/body ranking")
    q.add_argument("--no-figures", action="store_true")
    q.add_argument("--palette", default="scirep2025", choices=["scirep2025", "nature", "roadmap", "cvd"])
    q.add_argument("-o", "--out", default="chromstate_predict")
    q.set_defaults(func=cmd_predict)

    v = sub.add_parser("views", help="presentation figures comparing state calls between conditions",
                       description="Seven views of hard state calls compared across conditions: alluvial, "
                                   "transitions, chord, barcodes, metagene, promoters, fingerprint. "
                                   "A view whose input is not given is skipped.")
    v.add_argument("--calls", action="append", required=True, metavar="NAME=FILE",
                   help="condition name and its dense segmentation BED (<sample>_segments.bed); "
                        "repeat once per condition, in display order")
    v.add_argument("--reference", default=None, help="condition the others are compared with (default: the first)")
    v.add_argument("--figures", default="all",
                   help="comma-separated views to draw: alluvial, transitions, chord, barcodes, metagene, "
                        "promoters, fingerprint (default all)")
    v.add_argument("--skip", default="", help="comma-separated views to leave out")
    v.add_argument("--gtf", default=None, help="gene annotation (GTF, gene records): promoter and gene views")
    v.add_argument("--genes-bed", default=None, help="gene annotation as BED6, instead of --gtf")
    v.add_argument("--gene-type", default="protein_coding",
                   help="GTF gene_type/gene_biotype to keep; 'all' keeps every gene (default protein_coding)")
    v.add_argument("--gene-sets", default=None,
                   help="gene<TAB>set table: one metagene column and one promoter bar group per set")
    v.add_argument("--genes", action="append", default=None, metavar="G1,G2,...",
                   help="genes for the barcode view (comma-separated, or a file with one per line); "
                        "repeat for a further barcode figure")
    v.add_argument("--emissions", default=None, help="emissions.tsv of the model: the fingerprint view")
    v.add_argument("--state-labels", default=None,
                   help="table with a 'label' column, one row per row of --emissions (model/states.tsv): "
                        "use when the emission rows are not named like the states in the calls")
    v.add_argument("--state-groups", default=None,
                   help="TSV with columns state, group and optionally name, color: display order, grouping "
                        "and names of the states (default: grouped by state family)")
    v.add_argument("--exclude-states", default="", help="comma-separated state labels to leave out of every view")
    v.add_argument("--bin-size", type=int, default=None, help="bin width of the calls in bp (default: inferred)")
    v.add_argument("--chroms", default=None, help="comma-separated chromosomes to use (default all)")
    v.add_argument("--promoter-window", type=int, default=1000, help="promoter: TSS +/- this many bp (default 1000)")
    v.add_argument("--metagene-window", type=int, default=10_000,
                   help="metagene view: TSS +/- this many bp (default 10000)")
    v.add_argument("--gene-flank", type=float, default=0.15,
                   help="barcode view: flank each side as a fraction of the gene length (default 0.15)")
    v.add_argument("--barcode-columns", type=int, default=None, help="columns of the barcode figure (default 1 or 2)")
    v.add_argument("--chord-target", default=None, help="condition of the chord view (default: the last)")
    v.add_argument("--chord-scope", default="promoters", choices=["promoters", "genome"],
                   help="bins counted in the chord view (default promoters; genome without an annotation)")
    v.add_argument("--font-scale", type=float, default=1.0, help="multiply every type size (default 1.0)")
    v.add_argument("--formats", default="png,pdf", help="comma-separated file formats (default png,pdf)")
    v.add_argument("--dpi", type=int, default=300)
    v.add_argument("--prefix", default="", help="text put before every file name")
    v.add_argument("-o", "--out", default="chromstate_views")
    v.set_defaults(func=cmd_views)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        from chromstate import __version__

        print(__version__)
        return 0
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    import warnings

    # Print each distinct warning once per command. Some notes (the cross-validation fold
    # note, for one) are raised on every call of an inner function, and Python's own
    # once-per-location bookkeeping is reset whenever a library touches the filters.
    shown = set()
    show = warnings.showwarning

    def show_once(message, category, filename, lineno, file=None, line=None):
        key = (category, str(message))
        if key not in shown:
            shown.add(key)
            show(message, category, filename, lineno, file, line)

    warnings.showwarning = show_once
    try:
        return args.func(args)
    except _USER_ERRORS as exc:
        if os.environ.get("CHROMSTATE_DEBUG"):
            raise
        # Bad input or an unsupported combination: one line, not a traceback.
        # CHROMSTATE_DEBUG=1 shows the full traceback.
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"chromstate: error: {msg}", file=sys.stderr)
        return 2
    finally:
        warnings.showwarning = show


#: Exceptions the package raises for bad input, missing files, unsupported option
#: combinations and missing optional dependencies.
_USER_ERRORS = (ValueError, KeyError, FileNotFoundError, ImportError, NotImplementedError)


if __name__ == "__main__":
    raise SystemExit(main())
