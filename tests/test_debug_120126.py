"""Regression tests for the errors recorded in debug_120126.txt (E1-E8, E16-E18)."""

from __future__ import annotations

import json
import os
import re
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import chromstate as cs
from chromstate import regulation as rg
from chromstate.cli import main
from chromstate.compare import (
    _region_occupancy,
    differential_report,
    permuted_region_state_tests,
    region_noise_floor,
)
from chromstate.dataset import merged_window_bp
from chromstate.dynamics import _region_membership, differential_regions, replicate_noise_floor
from chromstate.genome import BinSet, Genome
from chromstate.pipeline import RunConfig, run_pipeline
from chromstate.regions import RegionScheme
from chromstate.simulate import DEFAULT_STATES, simulate, write_demo_files

GROUPS = {"ctrl": ["a1", "a2"], "drug": ["b1", "b2"]}


@pytest.fixture(scope="module")
def fitted():
    ds, truth = simulate(
        n_bins=2000, n_chroms=3, samples=("a1", "a2", "b1", "b2"), treated=("b1", "b2"),
        perturbation={"responder_fraction": 0.7, "from_state": "ReprPC", "to_state": "TssA"},
        seed=11, blur=0.1,
    )
    cs.normalize(ds)
    seg = cs.fit(ds, n_states=truth.n_states, n_restarts=2, seed=0)
    return ds, truth, seg


@pytest.fixture(scope="module")
def demo_files(tmp_path_factory):
    data = tmp_path_factory.mktemp("demo")
    manifest = write_demo_files(str(data), seed=38, n_bins=250)
    return manifest, str(data / "chrom.sizes")


# -- E1: negative multinomial has no per-mark attribution ---------------------------


def test_quantify_skips_attribution_for_negative_multinomial():
    ds, truth = simulate(n_bins=600, n_chroms=2, seed=4)
    cs.normalize(ds)
    seg = cs.fit(ds, n_states=5, emission="negative_multinomial", n_restarts=1, max_restarts=1, seed=0)
    table = cs.quantify(seg)
    assert len(table) == ds.n_rows
    assert "attribution_skipped" in table.attrs
    assert not [c for c in table.columns if c.startswith("llr_")]
    assert {"state", "confidence", "entropy"} <= set(table.columns)
    # the decomposable emissions still carry the attribution columns
    nb = cs.quantify(cs.fit(ds, n_states=5, n_restarts=1, max_restarts=1, seed=0))
    assert "attribution_skipped" not in nb.attrs
    assert [c for c in nb.columns if c.startswith("llr_")]


def test_cli_fit_negative_multinomial_exits_zero(demo_files, tmp_path):
    manifest, sizes = demo_files
    out = tmp_path / "nm"
    code = main(["fit", "--manifest", manifest, "--chrom-sizes", sizes, "-k", "5",
                 "--emission", "negative_multinomial", "--restarts", "1", "-o", str(out)])
    assert code == 0
    assert (out / "quantification.tsv.gz").exists()
    assert (out / "figures" / "emissions.pdf").exists()
    assert not (out / "figures" / "attribution.pdf").exists()


# -- E4: permutation importance averages losses, not predictions ------------------------


def _linear_task(n=900, b=2.0, c=1.0, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    xa, xb, xc = rng.normal(size=(3, n))
    y = b * xa + c * xb + rng.normal(0, noise, n)
    X = pd.DataFrame({"P_occ_A": xa, "P_occ_B": xb, "P_occ_C": xc},
                     index=[f"g{i}" for i in range(n)])
    groups = np.array([f"chr{i % 6 + 1}" for i in range(n)])
    task = rg.ExpressionTask(X, pd.Series(y, index=X.index), groups, "level", "linear toy")
    expected = {"A": 2 * b * b / np.var(y), "B": 2 * c * c / np.var(y), "C": 0.0}
    return task, expected


def _linear_model(seed):
    from sklearn.linear_model import LinearRegression

    return LinearRegression()


def test_unique_r2_is_the_mean_permutation_loss():
    """For y = b x + ..., permuting x raises the squared error by 2 b^2 var(x) per gene.
    Averaging the permuted predictions before the loss gave about half of that."""
    task, expected = _linear_task()
    imp = rg.state_importance(task, model=_linear_model, n_perm=20, n_boot=200, seed=0)
    got = imp.table.set_index("state")["unique_r2"]
    assert got["A"] == pytest.approx(expected["A"], rel=0.15)
    assert got["B"] == pytest.approx(expected["B"], rel=0.15)
    assert abs(got["C"]) < 0.02
    lo = imp.table.set_index("state")["unique_lo"]
    hi = imp.table.set_index("state")["unique_hi"]
    assert lo["A"] <= got["A"] <= hi["A"]


def test_unique_r2_does_not_depend_on_the_number_of_permutations():
    task, _ = _linear_task(seed=1)
    few = rg.state_importance(task, model=_linear_model, n_perm=2, n_boot=10, seed=0)
    many = rg.state_importance(task, model=_linear_model, n_perm=30, n_boot=10, seed=0)
    a_few = few.table.set_index("state").loc["A", "unique_r2"]
    a_many = many.table.set_index("state").loc["A", "unique_r2"]
    # the old estimator gave a ratio of (1 + 1/2) / (1 + 1/30) = 1.45
    assert a_few / a_many == pytest.approx(1.0, abs=0.12)


# -- E3 / E7: a noise floor is compared with the statistic it was measured on ---------


def test_region_floor_is_compared_with_region_tv(fitted):
    ds, truth, seg = fitted
    rep = differential_report(seg, GROUPS, tile_bins=10, genome_tests=False)
    floor = rep.noise_floor
    assert floor.level == "region"
    tab = rep.regions["ctrl_vs_drug"]
    dcols = [f"delta_{lbl}" for lbl in seg.labels]
    region_tv = 0.5 * tab[dcols].abs().sum(axis=1).to_numpy()
    assert np.allclose(tab["region_tv"], region_tv)
    # the mean of per-bin TV is never below the TV of the mean, and is larger somewhere
    assert (tab["tv_distance"] >= tab["region_tv"] - 1e-12).all()
    assert (tab["tv_distance"] > tab["region_tv"] + 1e-6).any()
    assert (tab["above_noise_floor"] == (tab["region_tv"] > floor.threshold)).all()
    assert (tab["confident_change"] == (tab["significant"] & tab["above_noise_floor"])).all()
    # the floor itself is on the region_tv scale: the same statistic between two replicates
    bins = ds.bins.loc[ds.sample_mask("a1"), ["chrom", "start", "end"]].reset_index(drop=True)
    members = _region_membership(bins, tab)
    d = 0.5 * np.abs(_region_occupancy(seg, "a1", members) - _region_occupancy(seg, "a2", members)).sum(axis=1)
    pair = floor.per_condition.query("sample_a == 'a1' and sample_b == 'a2'")
    assert float(pair["median"].iloc[0]) == pytest.approx(float(np.median(d)))


def test_bin_floor_is_still_compared_with_tv_distance(fitted):
    ds, truth, seg = fitted
    floor = replicate_noise_floor(seg, GROUPS)
    assert floor.level == "bin"
    res = differential_regions(seg, GROUPS["ctrl"], GROUPS["drug"], tile_bins=10, noise_floor=floor)
    tab = res.table
    assert (tab["above_noise_floor"] == (tab["tv_distance"] > floor.threshold)).all()


def test_region_floor_under_the_null_is_not_exceeded_more_by_region_tv(fitted):
    """Splitting replicates of one condition: the matching statistic clears the floor no
    more often than the mismatched one did (which is what made the old comparison lax)."""
    ds, truth, seg = fitted
    tiles = differential_regions(seg, ["a1"], ["a2"], tile_bins=10).table
    floor = region_noise_floor(seg, {"ctrl": ["a1", "a2"]}, tiles)
    assert float((tiles["region_tv"] > floor.threshold).mean()) == pytest.approx(0.05, abs=0.01)
    assert (tiles["tv_distance"] > floor.threshold).mean() >= (tiles["region_tv"] > floor.threshold).mean()


# -- E2, E7, E17: one pipeline run -------------------------------------------------------


def _fine_sim(seed=3):
    scale = 10 / 200
    states = {k: tuple(v * scale for v in vals) for k, vals in DEFAULT_STATES.items()}
    return simulate(n_bins=4000, n_chroms=3, samples=("a1", "a2", "b1", "b2"), treated=("b1", "b2"),
                    states=states, self_transition=1 - 0.08 / 20, dispersion=0.15,
                    perturbation={"responder_fraction": 0.6, "from_state": "ReprPC", "to_state": "TssA"},
                    seed=seed, bin_size=10)


def _features(n_per_chrom=6, step=6_000, length=2_000, first=5_000):
    rows = []
    for c in range(3):
        for i in range(n_per_chrom):
            start = first + i * step
            rows.append({"gene_id": f"c{c}g{i}", "name": f"C{c}G{i}", "chrom": f"chr{c + 1}",
                         "start": start, "end": start + length, "strand": "+" if i % 2 else "-"})
    return cs.FeatureSet(pd.DataFrame(rows))


def test_runconfig_with_spikein_is_json_serialisable():
    cfg = RunConfig(norm="spikein", spikein={("a1", "H3K4me3"): 1200.0, ("b1", "H3K4me3"): 900.0})
    d = json.loads(json.dumps(cfg.to_dict()))
    assert d["spikein"] == {"a1|H3K4me3": 1200.0, "b1|H3K4me3": 900.0}
    assert cfg.spikein[("a1", "H3K4me3")] == 1200.0  # the config itself is unchanged


def test_pipeline_spikein_report_floor_and_figures(tmp_path):
    fine, truth = _fine_sim()
    spikein = {(s, m): 1000.0 + 50.0 * i for i, s in enumerate(fine.samples) for m in fine.marks}
    cfg = RunConfig(mode="gene", resolution=10, fit_bin_size=200, n_states=5, norm="spikein",
                    spikein=spikein, scheme=RegionScheme(regulatory_flank=3_000), n_restarts=1,
                    max_restarts=1, verbose=False, min_element_score=40)
    out = str(tmp_path / "run")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_pipeline(fine, out, cfg, features=_features(), groups=GROUPS)
    messages = [str(w.message) for w in caught]
    assert not [m for m in messages if "figures have been opened" in m], messages
    assert not [m for m in messages if "Mean of empty slice" in m], messages

    # E2: the report is written and its settings block is valid JSON
    text = open(os.path.join(out, "REPORT.md")).read()
    settings = json.loads(re.search(r"```json\n(.*?)\n```", text, flags=re.S).group(1))
    assert settings["norm"] == "spikein" and len(settings["spikein"]) == len(spikein)
    assert res.report == text.rstrip("\n")

    # E7: the two promoter tables use one floor and agree on what clears it
    a = pd.read_csv(os.path.join(out, "differential", "promoters_ctrl_vs_drug.tsv"), sep="\t")
    b = pd.read_csv(os.path.join(out, "differential", "promoter_regions_ctrl_vs_drug.tsv"), sep="\t")
    assert list(a["name"]) == list(b["name"])
    assert (a["above_noise_floor"] == b["above_noise_floor"]).all()
    assert (a["confident_change"] == b["confident_change"]).all()
    floors = set(re.findall(r"noise floor of ([0-9.]+[0-9])", text))
    notes = open(os.path.join(out, "differential", "promoter_NOTES.md")).read()
    floors |= set(re.findall(r"noise floor of ([0-9.]+[0-9])", notes))
    assert len(floors) == 1, floors
    assert os.path.exists(os.path.join(out, "figures", "state_percentages.pdf"))
    assert os.path.exists(os.path.join(out, "figures", "volcano_promoters_ctrl_vs_drug.pdf"))


# -- E6: gene-mode memory estimate counts overlapping windows once -----------------------


def test_merged_window_bp_matches_the_tiling():
    sizes = {"chr1": 100_000, "chr2": 40_000}
    genes = pd.DataFrame({
        "gene_id": ["g1", "g2", "g3", "g4"], "name": ["g1", "g2", "g3", "g4"],
        "chrom": ["chr1", "chr1", "chr1", "chr2"],
        "start": [10_000, 12_000, 80_000, 30_000], "end": [14_000, 20_000, 90_000, 38_000],
        "strand": ["+", "-", "+", "+"],
    })
    windows = RegionScheme(regulatory_flank=5_000).regulatory(cs.FeatureSet(genes))
    naive = int((windows["end"] - windows["start"]).sum())
    merged = merged_window_bp(windows, sizes)
    binset = BinSet.from_regions(windows, bin_size=10, genome=Genome(sizes))
    assert merged == len(binset) * 10
    assert merged < naive
    assert merged_window_bp(windows, sizes, chroms=["chr2"]) == 15_000  # 25,000-40,000, clipped


# -- E8: one version -------------------------------------------------------------------


def test_version_is_the_pyproject_version():
    here = os.path.dirname(os.path.abspath(__file__))
    text = open(os.path.join(here, os.pardir, "pyproject.toml")).read()
    declared = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.M).group(1)
    assert cs.__version__ == declared


# -- E16: regions without bins ---------------------------------------------------------


def test_regions_without_bins_give_nan_without_warnings(fitted):
    ds, truth, seg = fitted
    regions = pd.DataFrame({"chrom": ["chr1", "chr1", "chrNone"], "start": [0, 10**9, 0],
                            "end": [2000, 10**9 + 2000, 2000], "name": ["ok", "beyond", "nochrom"]})
    bins = ds.bins.loc[ds.sample_mask("a1"), ["chrom", "start", "end"]].reset_index(drop=True)
    members = _region_membership(bins, regions)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        occ = _region_occupancy(seg, "a1", members)
        perm = permuted_region_state_tests(seg, GROUPS["ctrl"], GROUPS["drug"], regions)
    assert np.isfinite(occ[0]).all() and np.isnan(occ[1:]).all()
    assert not perm.loc[perm["name"] != "ok", "tested"].any()


# -- E18: bad input ends in one line and a non-zero code ---------------------------------


def test_cli_reports_bad_input_in_one_line(demo_files, tmp_path, capsys, monkeypatch):
    manifest, sizes = demo_files
    monkeypatch.delenv("CHROMSTATE_DEBUG", raising=False)
    code = main(["fit", "--manifest", manifest, "--chrom-sizes", str(tmp_path / "missing.sizes"),
                 "-o", str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("chromstate: error:") and "Traceback" not in err
    assert len(err.strip().splitlines()) == 1

    # a definitions table needs the negative binomial; with another emission: one line
    code = main(["fit", "--manifest", manifest, "--chrom-sizes", sizes, "-k", "5", "--states", "default",
                 "--emission", "gaussian", "--restarts", "1", "--no-figures", "-o", str(tmp_path / "o2")])
    err = capsys.readouterr().err
    assert code == 2 and "chromstate: error: state definitions" in err and "Traceback" not in err

    # the traceback is still available on request
    monkeypatch.setenv("CHROMSTATE_DEBUG", "1")
    with pytest.raises(FileNotFoundError):
        main(["fit", "--manifest", manifest, "--chrom-sizes", str(tmp_path / "missing.sizes")])


def test_cli_run_rejects_unknown_sample_before_reading_data(demo_files, tmp_path):
    manifest, sizes = demo_files
    gtf = tmp_path / "g.gtf"
    gtf.write_text('chr1\tsim\tgene\t2001\t4000\t.\t+\t.\tgene_id "G1"; gene_name "G1";\n')
    with pytest.raises(SystemExit, match="unknown sample 'nosuch'"):
        main(["run", "--manifest", manifest, "--chrom-sizes", sizes, "--gtf", str(gtf),
              "--groups", "A=control;B=nosuch", "-o", str(tmp_path / "r")])


def test_cli_prints_a_repeated_warning_once(monkeypatch):
    """E19c: a note raised on every inner call is shown once per command."""
    import argparse

    import chromstate.cli as cli

    def noisy(args):
        for _ in range(5):
            with warnings.catch_warnings():  # a library touching the filters resets Python's registry
                pass
            warnings.warn("only 2 chromosome(s): folds are 3 consecutive gene blocks", RuntimeWarning,
                          stacklevel=2)
        return 0

    def parser():
        p = argparse.ArgumentParser()
        p.set_defaults(func=noisy, command="noisy")
        return p

    monkeypatch.setattr(cli, "build_parser", parser)
    before = warnings.showwarning
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        assert cli.main([]) == 0
    assert len([w for w in shown if "only 2 chromosome(s)" in str(w.message)]) == 1
    assert warnings.showwarning is before


# -- E5: small model tables are fitted with one OpenMP thread -----------------------------


def test_model_thread_limit(monkeypatch):
    from threadpoolctl import threadpool_info

    from chromstate._threads import SMALL_TABLE_ROWS, model_thread_limit, model_threads

    monkeypatch.delenv("CHROMSTATE_MODEL_THREADS", raising=False)
    assert model_threads(500, 50) == 1
    assert model_threads(SMALL_TABLE_ROWS, 2) is None
    monkeypatch.setenv("CHROMSTATE_MODEL_THREADS", "3")
    assert model_threads(500, 50) == 3
    monkeypatch.setenv("CHROMSTATE_MODEL_THREADS", "0")
    assert model_threads(500, 50) is None
    monkeypatch.setenv("CHROMSTATE_MODEL_THREADS", "many")
    with pytest.raises(ValueError, match="CHROMSTATE_MODEL_THREADS"):
        model_threads(500, 50)
    monkeypatch.delenv("CHROMSTATE_MODEL_THREADS")

    from sklearn.ensemble import HistGradientBoostingRegressor  # loads the OpenMP runtime

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 4)), rng.normal(size=200)
    before = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "openmp"]
    with model_thread_limit(*X.shape) as n:
        assert n == 1
        inside = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "openmp"]
        one = HistGradientBoostingRegressor(max_iter=20, random_state=0).fit(X, y).predict(X)
    after = [p["num_threads"] for p in threadpool_info() if p["user_api"] == "openmp"]
    assert inside and all(t == 1 for t in inside)
    assert after == before  # the limit is undone on exit
    with model_thread_limit(SMALL_TABLE_ROWS, 2) as n:
        assert n is None
    # the thread count does not change the fitted model
    many = HistGradientBoostingRegressor(max_iter=20, random_state=0).fit(X, y).predict(X)
    assert np.allclose(one, many)
