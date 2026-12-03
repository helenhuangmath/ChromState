"""chromstate views: state calls read back from segment BEDs, and every figure drawn."""

import os

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from chromstate import views
from chromstate.cli import main

STATES = ["Quies", "TssA", "TssFlnk", "TssBiv", "ReprPC_1", "ReprPC_2", "Het", "Quies_2"]


@pytest.fixture()
def inputs(tmp_path):
    rng = np.random.default_rng(0)
    n = 600  # 200-bp bins per chromosome
    base = {ch: rng.integers(0, len(STATES), n) for ch in ("chr1", "chr2")}
    paths = {}
    for cond, flip in (("TN", 0.0), ("TMEM", 0.2), ("TEX", 0.4)):
        rows = []
        for ch, st in base.items():
            st = np.where(rng.random(n) < flip, rng.integers(0, len(STATES), n), st)
            edges = np.flatnonzero(np.r_[True, st[1:] != st[:-1], True])
            rows += [(ch, a * 200, b * 200, STATES[st[a]], 0, ".") for a, b in zip(edges[:-1], edges[1:])]
        paths[cond] = str(tmp_path / f"{cond}_segments.bed")
        pd.DataFrame(rows).to_csv(paths[cond], sep="\t", header=False, index=False)
    genes = [("chr1", 10_000 + 9_000 * i, 14_000 + 9_000 * i, f"G{i}", 0, "+-"[i % 2]) for i in range(12)]
    bed = str(tmp_path / "genes.bed")
    pd.DataFrame(genes).to_csv(bed, sep="\t", header=False, index=False)
    sets = str(tmp_path / "sets.tsv")
    pd.DataFrame({"gene": [g[3] for g in genes], "cluster": ["C1", "C2"] * 6}).to_csv(sets, sep="\t", index=False)
    em = str(tmp_path / "emissions.tsv")
    pd.DataFrame(rng.random((len(STATES), 3)) + 0.01, index=STATES,
                 columns=["H3K4me3", "H3K27me3", "H3K9me3"]).to_csv(em, sep="\t")
    return {"paths": paths, "bed": bed, "sets": sets, "em": em, "tmp": tmp_path}


def test_calls_round_trip_and_groups(inputs):
    calls = views.read_calls(inputs["paths"], exclude=["Quies"])
    assert calls.bin_size == 200 and calls.n_bins == {"chr1": 600, "chr2": 600}
    assert "Quies" not in calls.labels and calls.labels[0] == "TssA" and calls.labels[-1] == "Quies_2"
    # every bin of the BED comes back with its own label; the excluded state is -1
    bed = pd.read_csv(inputs["paths"]["TEX"], sep="\t", header=None)
    row = bed.iloc[7]
    i = calls.offset[row[0]] + row[1] // 200
    got = calls.state["TEX"][i]
    assert (got == -1 and row[3] == "Quies") or calls.labels[got] == row[3]
    groups = views.default_groups(calls)
    assert groups.names == ["Active TSS", "TSS flank", "Bivalent", "Polycomb", "Heterochromatin", "Quiescent"]
    assert groups.names[groups.index[calls.labels.index("ReprPC_2")]] == "Polycomb"
    assert (groups.of(calls.state["TN"])[calls.state["TN"] < 0] == -1).all()
    enr = views.transition_enrichment(calls, "TN", "TMEM")
    assert (np.diag(enr) > 0).all()  # most bins keep their state


def test_promoter_groups_sum_to_one(inputs):
    calls = views.read_calls(inputs["paths"])
    groups = views.default_groups(calls)
    genes = views.read_genes(inputs["bed"], calls.chroms)
    assert genes.loc["G1", "tss"] == genes.loc["G1", "end"] - 1  # minus strand
    comp = views.promoter_groups(calls, groups, genes, genes.index, "TEX")
    assert comp.sum() == pytest.approx(1.0)


def test_cli_draws_every_view(inputs, capsys):
    out = inputs["tmp"] / "views"
    argv = ["views", "-o", str(out), "--genes-bed", inputs["bed"], "--gene-sets", inputs["sets"],
            "--emissions", inputs["em"], "--genes", "G1,G2,G3", "--genes", "G4,G5", "--formats", "png",
            "--dpi", "40", "--exclude-states", "Quies", "--prefix", "t_"]
    for cond, path in inputs["paths"].items():
        argv += ["--calls", f"{cond}={path}"]
    keys = ("font.size", "axes.linewidth", "axes.spines.top", "pdf.fonttype")
    before = {k: matplotlib.rcParams[k] for k in keys}
    assert main(argv) == 0
    made = sorted(p.name for p in out.iterdir())
    assert made == sorted(f"t_{n}.png" for n in [
        "alluvial_genome", "alluvial_promoters", "transition_matrices", "chord_promoters_TN_to_TEX",
        "state_barcodes", "state_barcodes_G4_G5", "metagene_by_set", "promoter_states_by_set",
        "state_fingerprint"])
    # the caller's figure style is left as it was
    assert {k: matplotlib.rcParams[k] for k in keys} == before


def test_views_without_annotation_and_bad_input(inputs, capsys):
    out = inputs["tmp"] / "plain"
    two = {k: inputs["paths"][k] for k in ("TN", "TEX")}
    files = views.make_views(two, str(out), formats=["png"], dpi=40)
    assert sorted(p.name for p in out.iterdir()) == [
        "alluvial_genome.png", "chord_genome_TN_to_TEX.png", "transition_matrices.png"]
    assert len(files) == 3
    assert "skipped, needs --gtf" in capsys.readouterr().out
    assert main(["views", "--calls", f"TN={two['TN']}", "-o", str(out)]) == 2          # one condition
    assert main(["views", "--calls", f"TN={two['TN']}", "--calls", f"TEX={two['TEX']}", "--reference", "X",
                 "-o", str(out)]) == 2
    assert main(["views", "--calls", f"TN={two['TN']}", "--calls", f"TEX={two['TEX']}", "--figures", "pie",
                 "-o", str(out)]) == 2
    assert "chromstate: error:" in capsys.readouterr().err


def test_save_view_writes_one_file(inputs):
    calls = views.read_calls(inputs["paths"], exclude=["Quies"])
    fig = views.view_transitions(calls, "TN", ["TEX"])
    path = views.save_view(fig, str(inputs["tmp"] / "sub" / "transitions.png"), dpi=60)
    assert os.path.getsize(path) > 0 and path.endswith("transitions.png")
    with pytest.raises(ValueError, match="extension"):
        views.save_view(views.view_transitions(calls, "TN", ["TEX"]), str(inputs["tmp"] / "noext"))


def test_size_text():
    assert views._size_text(2.56e9) == "2.56 Gb"
    assert views._size_text(1.2e6) == "1.2 Mb"
    assert views._size_text(6e5) == "600 kb"
    assert views._size_text(400) == "400 bp"


def test_max_restarts_option(monkeypatch):
    import argparse

    from chromstate import cli
    from chromstate.model.core import DEFAULT_MAX_RESTARTS

    assert cli._max_restarts(argparse.Namespace(max_restarts=None, restarts=3)) == DEFAULT_MAX_RESTARTS
    assert cli._max_restarts(argparse.Namespace(max_restarts=4, restarts=3)) == 4
    assert cli._max_restarts(argparse.Namespace(max_restarts=2, restarts=3)) == 3  # never below --restarts
    with pytest.raises(ValueError):
        cli._max_restarts(argparse.Namespace(max_restarts=0, restarts=3))
    seen = {}
    monkeypatch.setattr("chromstate.fit", lambda ds, **kw: seen.update(kw) or (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(cli, "_load", lambda args: None)
    with pytest.raises(RuntimeError, match="stop"):
        cli.main(["fit", "--manifest", "m.txt", "--chrom-sizes", "c.txt", "-k", "5",
                  "--max-restarts", "4", "--fit-fraction", "0.5", "-o", "x"])
    assert seen["max_restarts"] == 4 and seen["fit_fraction"] == 0.5 and seen["n_restarts"] == 3


def test_align_gene_ids_ignores_versions():
    from chromstate.regulation import align_gene_ids

    lfc = pd.Series([1.0, -2.0, 0.5], index=pd.Index(["ENSG1", "ENSG2", "ENSG9"], name="gene_id"))
    out = align_gene_ids(lfc, ["ENSG1.4", "ENSG2.1", "ENSG3.2"])
    assert out.to_dict() == {"ENSG1.4": 1.0, "ENSG2.1": -2.0}
    same = align_gene_ids(lfc, ["ENSG1", "ENSG2", "ENSG9"])
    assert same is lfc
    back = align_gene_ids(pd.Series([3.0], index=["ENSG5.7"]), ["ENSG5"])
    assert back.to_dict() == {"ENSG5": 3.0}
    # an id that is ambiguous without its version is dropped
    amb = align_gene_ids(pd.Series([1.0, 2.0], index=["ENSG7.1", "ENSG8"]), ["ENSG7.2", "ENSG7.3", "ENSG8.1"])
    assert amb.to_dict() == {"ENSG8.1": 2.0}


def test_predict_expression_per_condition():
    from chromstate.cli import _expression_per_sample

    expr = pd.DataFrame({"TN": [1.0, 2.0], "TEX": [3.0, 4.0], "x": [0.0, 0.0]}, index=["g1", "g2"])
    groups = {"TN": ["tn1", "tn2"], "TEX": ["tex1"]}
    out = _expression_per_sample(expr, groups, {"tn1", "tn2", "tex1"})
    assert sorted(out.columns) == ["tex1", "tn1", "tn2"]
    assert out["tn2"].tolist() == [1.0, 2.0] and out["tex1"].tolist() == [3.0, 4.0]
    with pytest.raises(ValueError):
        _expression_per_sample(expr[["x"]], groups, {"tn1"})


def test_bin_size_ignores_partial_last_bin(tmp_path):
    # the last segment of a chromosome ends at the chromosome length, not on a bin boundary
    rows = {"A": [("chr1", 0, 400, "TssA"), ("chr1", 400, 1000, "Quies"), ("chr1", 1000, 1137, "Quies"),
                  ("chr2", 0, 600, "ReprPC"), ("chr2", 600, 653, "TssA")],
            "B": [("chr1", 0, 200, "TssA"), ("chr1", 200, 1137, "Quies"),
                  ("chr2", 0, 653, "ReprPC")]}
    paths = {}
    for c, r in rows.items():
        paths[c] = str(tmp_path / f"{c}.bed")
        pd.DataFrame(r).to_csv(paths[c], sep="\t", header=False, index=False)
    calls = views.read_calls(paths)
    assert calls.bin_size == 200
    assert calls.n_bins == {"chr1": 6, "chr2": 4}
