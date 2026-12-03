"""Seven presentation views of hard state calls compared across conditions.

Input is one dense segmentation BED per condition (``<sample>_segments.bed`` from
``chromstate fit`` or ``run``), read back as one state call per bin. One condition is the
reference; the others are compared with it.

==============  =====================================================================
``alluvial``    state group of every bin, reference in the middle, one condition a side
``transitions`` reference state x other state, log2 observed / expected
``chord``       bins that change group between the reference and one condition
``barcodes``    state strips along chosen genes, one row per condition
``metagene``    state-group composition around the TSS, one column per gene set
``promoters``   dominant promoter state group per gene set and condition
``fingerprint`` mark signal per state as a dot matrix, with each state's share
==============  =====================================================================

    from chromstate import views
    files = views.make_views({"TN": "Naive_segments.bed", "TEX": "Cl13_segments.bed"},
                             "views_out", gtf="genes.gtf.gz", emissions="emissions.tsv")

Each ``view_*`` function returns a matplotlib figure; write it with :func:`save_view`.

The figures are drawn large (16-22 pt type) for slides and posters; ``font_scale``
shrinks or enlarges every label. They do not use the journal style of :mod:`chromstate.viz`.
"""

from __future__ import annotations

import gzip
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .model.annotate import display_order

#: Names of the figures, in the order they are drawn.
FIGURES = ["alluvial", "transitions", "chord", "barcodes", "metagene", "promoters", "fingerprint"]

NONE = -1  # excluded state, or a bin outside the calls

#: State family (label before ``_``) -> display group.
FAMILY_GROUP = {
    "TssA": "Active TSS", "TssFlnk": "TSS flank", "TssBiv": "Bivalent", "BivFlnk": "Bivalent",
    "EnhA": "Enhancer", "EnhWk": "Enhancer", "EnhBiv": "Enhancer", "Tx": "Transcribed",
    "TxWk": "Transcribed", "ReprPC": "Polycomb", "ReprPCWk": "Polycomb", "Het": "Heterochromatin",
    "HetWk": "Heterochromatin", "ZNF/Rpts": "Heterochromatin", "Quies": "Quiescent",
}
GROUP_ORDER = ["Active TSS", "TSS flank", "Bivalent", "Enhancer", "Transcribed", "Polycomb",
               "Heterochromatin", "Quiescent"]
GROUP_COLORS = {"Active TSS": "#D8392B", "TSS flank": "#F2A33A", "Bivalent": "#3FA34D",
                "Enhancer": "#E8D21F", "Transcribed": "#1B9E9E", "Polycomb": "#1F3A8A",
                "Heterochromatin": "#8E5EA8", "Quiescent": "#D4D4D4"}
#: A promoter whose bins tie between groups goes to the first of these.
TIE_ORDER = ["Active TSS", "Bivalent", "TSS flank", "Enhancer", "Transcribed", "Polycomb",
             "Heterochromatin", "Quiescent"]
FAMILY_NAME = {
    "TssA": "Active TSS", "TssFlnk": "TSS flank", "TssBiv": "Bivalent TSS", "BivFlnk": "Bivalent flank",
    "EnhA": "Active enhancer", "EnhWk": "Weak enhancer", "EnhBiv": "Bivalent enhancer",
    "Tx": "Transcribed", "TxWk": "Weak transcription", "ReprPC": "Polycomb",
    "ReprPCWk": "Polycomb, weak", "Het": "Heterochromatin", "HetWk": "Weak het.",
    "ZNF/Rpts": "ZNF/repeats", "Quies": "Quiescent",
}
MARK_COLORS = {"H3K4me3": "#D8392B", "H3K27ac": "#F2A33A", "H3K27me3": "#1F3A8A",
               "H3K9me3": "#8E5EA8", "H3K4me1": "#E8D21F", "H3K36me3": "#1B9E9E"}
SET_COLORS = ["#7FB2D6", "#1F78B4", "#8CCB5E", "#33A02C", "#F47C7A", "#E31A1C", "#FDBF6F",
              "#FF7F00", "#CAB2D6", "#6A3D9A", "#B15928", "#666666"]
CONDITION_COLORS = ["#5DBE9F", "#F98B62", "#8799C8", "#E78AC3", "#A6D854", "#FFD92F", "#B3B3B3"]
_SPARE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442"]
BIG, MID, SMALL = 22.0, 19.0, 16.0  # type sizes in points at font_scale 1


# -- data -------------------------------------------------------------------------------


@dataclass
class StateCalls:
    """Hard state calls of several conditions on one shared bin grid.

    ``state[c]`` is one long ``int8`` vector over all chromosomes: an index into
    ``labels`` (display order), or -1 where the bin has no call or its state is excluded.
    """

    conditions: List[str]
    labels: List[str]
    bin_size: int
    chroms: List[str]
    n_bins: Dict[str, int]
    offset: Dict[str, int]
    state: Dict[str, np.ndarray]
    names: Dict[str, str] = field(default_factory=dict)

    @property
    def called(self) -> np.ndarray:
        """Bins with a call in every condition."""
        out = np.ones(len(next(iter(self.state.values()))), dtype=bool)
        for v in self.state.values():
            out &= v >= 0
        return out


@dataclass
class StateGroups:
    """Display groups of the states: ``index[i]`` is the group of ``calls.labels[i]``."""

    names: List[str]
    colors: List[str]
    index: np.ndarray

    def of(self, state: np.ndarray) -> np.ndarray:
        """Group index per bin (-1 where the state is -1)."""
        return np.append(self.index, NONE).astype(np.int8)[state]


def short_state_name(label: str) -> str:
    """Short display name of a state mnemonic: ``HetWk_2`` -> ``Weak het. (2)``."""
    base, _, suffix = str(label).partition("_")
    name = FAMILY_NAME.get(base)
    if name is None:
        return str(label)
    return f"{name} ({suffix})" if suffix else name


def read_state_table(path: str) -> pd.DataFrame:
    """Read a ``--state-groups`` table: columns ``state`` and ``group``, optionally ``name``
    and ``color`` (of the group). Row order is the display order of the states."""
    tab = pd.read_csv(path, sep="\t", dtype=str)
    if "state" not in tab.columns or "group" not in tab.columns:
        raise ValueError(f"{path}: a state-groups table needs the columns 'state' and 'group'")
    if tab["state"].duplicated().any():
        raise ValueError(f"{path}: state listed twice: {tab.loc[tab['state'].duplicated(), 'state'].iloc[0]}")
    return tab


def _read_bed(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"segmentation BED not found: {path}")
    skip = 0
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith(("track", "browser", "#")):
                skip += 1
            else:
                break
    bed = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2, 3], skiprows=skip,
                      names=["chrom", "start", "end", "state"], dtype={"chrom": str, "state": str})
    if bed.empty:
        raise ValueError(f"{path}: no intervals")
    return bed


def read_calls(paths: Dict[str, str], bin_size: Optional[int] = None,
               exclude: Sequence[str] = (), order: Optional[Sequence[str]] = None,
               chroms: Optional[Sequence[str]] = None) -> StateCalls:
    """Read one dense segmentation BED per condition onto a shared bin grid.

    Parameters
    ----------
    paths
        Condition name -> BED file (chrom, start, end, state label; further columns ignored).
    bin_size
        Bin width in bp. By default the greatest common divisor of every start and length.
    exclude
        State labels left out of every figure, for example a no-signal state that only
        marks unmappable sequence.
    order
        Display order of the states; by default active promoters first, quiescent last.
    chroms
        Restrict to these chromosomes.
    """
    if len(paths) < 2:
        raise ValueError("views compare conditions: give at least two segmentation files")
    beds = {c: _read_bed(p) for c, p in paths.items()}
    if chroms is not None:
        beds = {c: b.loc[b["chrom"].isin(set(chroms))] for c, b in beds.items()}
        for c, b in beds.items():
            if b.empty:
                raise ValueError(f"{paths[c]}: no intervals on the requested chromosomes")
    if bin_size is None:
        # Every segment starts on a bin boundary, and every segment but the last of a
        # chromosome spans whole bins. The last one may end at the chromosome length, so
        # its length is left out.
        bin_size = 0
        for b in beds.values():
            last = b["chrom"].ne(b["chrom"].shift(-1)).to_numpy()
            inner = (b["end"] - b["start"]).to_numpy()[~last]
            if inner.size:
                bin_size = int(np.gcd(bin_size, np.gcd.reduce(inner)))
            bin_size = int(np.gcd(bin_size, np.gcd.reduce(b["start"].to_numpy())))
    if bin_size <= 0:
        raise ValueError("bin size must be positive")
    seen = list(dict.fromkeys(s for b in beds.values() for s in b["state"].unique()))
    unknown = [s for s in exclude if s not in seen]
    if unknown:
        raise ValueError(f"--exclude-states names state(s) that are not in the calls: {', '.join(unknown)}")
    kept = [s for s in seen if s not in set(exclude)]
    if order is not None:
        missing = [s for s in kept if s not in set(order)]
        if missing:
            raise ValueError(f"state(s) missing from the state-groups table: {', '.join(missing)}")
        labels = [s for s in order if s in set(kept)]
    else:
        labels = display_order(kept)
    if len(labels) > 126:
        raise ValueError("more than 126 states")
    code = {s: i for i, s in enumerate(labels)}
    chrom_names = list(dict.fromkeys(ch for b in beds.values() for ch in b["chrom"].unique()))
    n_bins = {ch: 0 for ch in chrom_names}
    for b in beds.values():
        for ch, end in b.groupby("chrom", sort=False)["end"].max().items():
            n_bins[ch] = max(n_bins[ch], int(-(-end // bin_size)))
    offset = dict(zip(chrom_names, np.cumsum([0] + [n_bins[ch] for ch in chrom_names])[:-1].tolist()))
    total = sum(n_bins.values())
    state = {}
    for c, b in beds.items():
        vec = np.full(total, NONE, dtype=np.int8)
        n = ((b["end"] - b["start"]) // bin_size).to_numpy(np.int64)
        first = (b["start"] // bin_size).to_numpy(np.int64) + b["chrom"].map(offset).to_numpy(np.int64)
        within = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        vec[np.repeat(first, n) + within] = np.repeat(
            b["state"].map(code).fillna(NONE).to_numpy(np.int8), n)
        state[c] = vec
    return StateCalls(list(paths), labels, int(bin_size), chrom_names, n_bins, offset, state,
                      {s: short_state_name(s) for s in labels})


def default_groups(calls: StateCalls, table: Optional[pd.DataFrame] = None) -> StateGroups:
    """Group the states by family (``TssA``, ``ReprPC_2`` -> Polycomb, ...), or as ``table`` says."""
    if table is not None:
        lookup = dict(zip(table["state"], table["group"]))
        group_of = [lookup[s] for s in calls.labels]
        names = list(dict.fromkeys(g for g in table["group"] if g in set(group_of)))
        colors = dict(GROUP_COLORS)
        if "color" in table.columns:
            colors.update({g: c for g, c in zip(table["group"], table["color"]) if isinstance(c, str) and c})
        if "name" in table.columns:
            calls.names.update({s: n for s, n in zip(table["state"], table["name"])
                                if isinstance(n, str) and n and s in calls.names})
    else:
        group_of = [FAMILY_GROUP.get(s.partition("_")[0], s) for s in calls.labels]
        present = set(group_of)
        names = [g for g in GROUP_ORDER if g in present]
        names += [g for g in dict.fromkeys(group_of) if g not in set(names)]
        colors = dict(GROUP_COLORS)
    spare = iter(_SPARE * 20)
    cols = [colors[g] if g in colors else next(spare) for g in names]
    return StateGroups(names, cols, np.array([names.index(g) for g in group_of], dtype=np.int8))


def read_genes(path: str, chroms: Sequence[str], gene_type: Optional[str] = "protein_coding") -> pd.DataFrame:
    """Genes from a GTF (gene records) or a BED6, indexed by gene name, with a 0-based ``tss``.

    ``gene_type`` filters GTF records on ``gene_type`` / ``gene_biotype``; ``None`` or
    ``"all"`` keeps every gene. A BED6 is taken as is.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"gene annotation not found: {path}")
    keep = set(chroms)
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    if re.search(r"\.bed(\.gz)?$", path):
        with opener(path, "rt") as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) >= 6 and f[0] in keep:
                    rows.append((f[3], f[0], int(f[1]), int(f[2]), f[5]))
    else:
        want = None if gene_type in (None, "all") else gene_type
        name_re = re.compile(r'gene_name "([^"]+)"')
        id_re = re.compile(r'gene_id "([^"]+)"')
        type_re = re.compile(r'gene_(?:bio)?type "([^"]+)"')
        with opener(path, "rt") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.split("\t", 9)
                if len(f) < 9 or f[2] != "gene" or f[0] not in keep:
                    continue
                if want is not None:
                    m = type_re.search(f[8])
                    if not m or m.group(1) != want:
                        continue
                m = name_re.search(f[8]) or id_re.search(f[8])
                if m:
                    rows.append((m.group(1), f[0], int(f[3]) - 1, int(f[4]), f[6]))
    genes = pd.DataFrame(rows, columns=["name", "chrom", "start", "end", "strand"])
    genes = genes.drop_duplicates("name").set_index("name")
    if genes.empty:
        raise ValueError(f"{path}: no genes on the chromosomes of the calls"
                         + (f" with gene type {gene_type!r}" if gene_type not in (None, "all") else ""))
    genes["tss"] = np.where(genes["strand"] == "-", genes["end"] - 1, genes["start"])
    return genes


def read_gene_sets(path: str, genes: pd.DataFrame) -> pd.Series:
    """Gene sets from a two-column table (gene, set; a header line is optional): gene -> set."""
    tab = pd.read_csv(path, sep="\t", header=None, dtype=str).iloc[:, :2]
    if tab.shape[1] < 2:
        raise ValueError(f"{path}: a gene-set table needs two columns, gene and set")
    tab.columns = ["gene", "set"]
    if tab.iloc[0, 0] not in genes.index and tab.iloc[0, 0].lower() in ("gene", "gene_name", "name", "symbol"):
        tab = tab.iloc[1:]
    sets = tab.drop_duplicates("gene").set_index("gene")["set"]
    sets = sets[sets.index.isin(genes.index)]
    if sets.empty:
        raise ValueError(f"{path}: none of the genes is in the annotation")
    return sets


def _window(calls: StateCalls, genes: pd.DataFrame, names, up: int, down: int) -> Tuple[np.ndarray, np.ndarray]:
    """Bin indices from ``up`` bp upstream to ``down`` bp downstream of each TSS, 5' -> 3'.

    Returns (genes x positions index into the genome vector, mask of positions on the chromosome).
    """
    g = genes.loc[list(names)]
    sign = np.where(g["strand"] == "-", -1, 1)[:, None]
    steps = np.arange(-(up // calls.bin_size), down // calls.bin_size + 1)[None, :]
    b = (g["tss"].to_numpy() // calls.bin_size)[:, None] + sign * steps
    nb = g["chrom"].map(calls.n_bins).to_numpy()[:, None]
    ok = (b >= 0) & (b < nb)
    idx = g["chrom"].map(calls.offset).to_numpy()[:, None] + np.clip(b, 0, nb - 1)
    return idx, ok


def promoter_mask(calls: StateCalls, genes: pd.DataFrame, window: int = 1000) -> np.ndarray:
    """Bins within ``window`` bp of a TSS."""
    idx, ok = _window(calls, genes, genes.index, window, window)
    mask = np.zeros(len(calls.called), dtype=bool)
    mask[idx[ok]] = True
    return mask


# -- drawing helpers --------------------------------------------------------------------


def _style():
    """Context with the rc settings of these figures; the caller's settings come back on exit."""
    import matplotlib as mpl

    ctx = mpl.rc_context()
    ctx.__enter__()
    mpl.rcdefaults()
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "Arimo", "DejaVu Sans"],
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 1.1})
    return ctx


def _styled(fn):
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        ctx = _style()
        try:
            return fn(*args, **kwargs)
        finally:
            ctx.__exit__(None, None, None)

    return wrapper


def _group_legend(fig, groups: StateGroups, fs: float, ncol: int, y: float) -> None:
    from matplotlib.patches import Rectangle

    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in zip(groups.names, groups.colors)],
               loc="lower center", ncol=ncol, fontsize=fs, frameon=False, bbox_to_anchor=(0.5, y),
               columnspacing=1.2, handlelength=1.2, handletextpad=0.4)


def _flow(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(a.astype(np.int64) * k + b, minlength=k * k).reshape(k, k).astype(float)


# -- figures ----------------------------------------------------------------------------


@_styled
def view_alluvial(calls: StateCalls, groups: StateGroups, reference: str, left: Optional[str],
                  right: str, mask: Optional[np.ndarray] = None, title: str = "",
                  font_scale: float = 1.0, text: float = 1.0):
    """State group of every bin: ``left`` <- ``reference`` -> ``right``.

    Ribbons take the colour of the reference group; bins that keep their group are drawn
    faint. ``left=None`` draws the reference and one condition only. ``text`` scales the
    labels apart from the title.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    k = len(groups.names)
    mask = calls.called if mask is None else (mask & calls.called)
    ref = groups.of(calls.state[reference])[mask]
    sides = [(side, c, _flow(ref, groups.of(calls.state[c])[mask], k))
             for side, c in ((-1, left), (1, right)) if c is not None]
    n = float(mask.sum())
    if n == 0:
        raise ValueError("no bin is called in every condition")
    gap, bw = 0.035 * n, 0.07
    top_y = n + gap * (k - 1)

    def stack(sizes):
        out, y = [], top_y
        for s in sizes:
            out.append((y, y - s))
            y -= s + gap
        return out

    fig, ax = plt.subplots(figsize=(8.6 if left is not None else 6.6, 8.2))
    centre = stack(sides[0][2].sum(1))
    t = np.linspace(0, 1, 60)
    ease = 3 * t ** 2 - 2 * t ** 3
    for side, cond, tab in sides:
        xs = 1.0 + side
        blocks = stack(tab.sum(0))
        pos = [b[0] for b in blocks]
        x0, x1 = 1.0 + side * bw / 2, xs - side * bw / 2
        for i in range(k):
            y = centre[i][0]
            for j in range(k):
                v = tab[i, j]
                if v:
                    xx = x0 + (x1 - x0) * t
                    upper = y + (pos[j] - y) * ease
                    lower = (y - v) + (pos[j] - y) * ease
                    ax.add_patch(Polygon(np.r_[np.c_[xx, upper], np.c_[xx[::-1], lower[::-1]]], closed=True,
                                         fc=groups.colors[i], ec="none", alpha=0.3 if i == j else 0.8))
                    y -= v
                    pos[j] -= v
        for j, (top, bot) in enumerate(blocks):
            ax.add_patch(Rectangle((xs - bw / 2, bot), bw, top - bot, fc=groups.colors[j], ec="none"))
            pct = f"{100 * tab.sum(0)[j] / n:.1f}%"
            if side < 0:
                ax.text(xs - (bw / 2 + 0.04), (top + bot) / 2, f"{groups.names[j]}  {pct}", ha="right",
                        va="center", fontsize=MID * text * font_scale, color="#222222")
            else:
                ax.text(xs + (bw / 2 + 0.04), (top + bot) / 2, pct, ha="left", va="center",
                        fontsize=MID * text * font_scale, color="#222222")
        ax.text(xs, -0.04 * n, cond, ha="center", va="top", fontsize=BIG * text * font_scale)
        if left is None:  # two columns: group names go beside the reference
            for i, (top, bot) in enumerate(centre):
                ax.text(1 - (bw / 2 + 0.04), (top + bot) / 2, groups.names[i], ha="right", va="center",
                        fontsize=MID * text * font_scale, color="#222222")
    for i, (top, bot) in enumerate(centre):
        ax.add_patch(Rectangle((1 - bw / 2, bot), bw, top - bot, fc=groups.colors[i], ec="none"))
    ax.text(1, -0.04 * n, reference, ha="center", va="top", fontsize=BIG * text * font_scale)
    if title:
        ax.text(1, top_y + 0.03 * n, title, ha="center", va="bottom", fontsize=BIG * font_scale)
    ax.set_xlim(-1.25 if left is not None else -0.45, 2.45)
    ax.set_ylim(-0.12 * n, top_y + 0.1 * n)
    ax.axis("off")
    return fig


def transition_enrichment(calls: StateCalls, a: str, b: str) -> np.ndarray:
    """log2 (observed + 1) / (expected + 1) of bins in state i in ``a`` and state j in ``b``."""
    k = len(calls.labels)
    m = calls.called
    tab = _flow(calls.state[a][m], calls.state[b][m], k)
    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / max(tab.sum(), 1.0)
    return np.log2((tab + 1) / (exp + 1))


@_styled
def view_transitions(calls: StateCalls, reference: str, others: Sequence[str], limit: float = 5.0,
                     diff_limit: float = 1.5, font_scale: float = 1.0):
    """Reference state (rows) against the state in each other condition (columns). With two
    other conditions a third panel shows the second minus the first."""
    import matplotlib.pyplot as plt

    k = len(calls.labels)
    mats = [(f"{reference} to {c}", transition_enrichment(calls, reference, c), limit, "RdBu_r") for c in others]
    if len(others) == 2:
        mats.append((f"{others[1]} minus {others[0]}", mats[1][1] - mats[0][1], diff_limit, "PuOr_r"))
    names = [calls.names[s] for s in calls.labels]
    fig, axes = plt.subplots(1, len(mats), figsize=(7.0 * len(mats), max(6.0, 9.0 * k / 14)), squeeze=False)
    axes = axes[0]
    for ax, (ttl, mat, lim, cmap) in zip(axes, mats):
        im = ax.imshow(mat, cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_xticks(range(k))
        ax.set_xticklabels(names, rotation=50, ha="right", fontsize=SMALL * font_scale)
        ax.set_yticks(range(k))
        ax.set_yticklabels(names if ax is axes[0] else [], fontsize=SMALL * font_scale)
        ax.set_title(ttl, fontsize=BIG * font_scale, pad=12)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        # the rotated state names hang below the matrix; keep the colour bar clear of the longest
        longest = max(len(n) for n in names)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.03,
                          pad=0.27 * max(1.0, font_scale * longest / 12), aspect=24,
                          shrink=0.85, ticks=[-lim, 0, lim])
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=SMALL * font_scale)
        cb.set_label("difference in log2" if cmap == "PuOr_r" else "log2 observed / expected",
                     fontsize=SMALL * font_scale)
    axes[0].set_ylabel(f"State in {reference}", fontsize=MID * font_scale)
    fig.subplots_adjust(wspace=0.06)
    return fig


@_styled
def view_chord(calls: StateCalls, groups: StateGroups, reference: str, target: str,
               mask: Optional[np.ndarray] = None, font_scale: float = 1.0):
    """Bins whose group differs between ``reference`` and ``target``; a ribbon carries the
    colour of the group it leaves. Along each arc the outgoing flows come first."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch, Wedge
    from matplotlib.path import Path

    k = len(groups.names)
    mask = calls.called if mask is None else (mask & calls.called)
    flow = _flow(groups.of(calls.state[reference])[mask], groups.of(calls.state[target])[mask], k)
    np.fill_diagonal(flow, 0)
    total = flow.sum()
    if total == 0:
        raise ValueError(f"no bin changes group between {reference} and {target}")
    pad = np.deg2rad(4)
    unit = (2 * np.pi - k * pad) / (2 * total)
    span = (flow.sum(1) + flow.sum(0)) * unit
    starts = np.cumsum(np.r_[0, span[:-1] + pad]) + np.pi / 2
    out_seg, in_seg = {}, {}
    for i in range(k):
        a = starts[i]
        for j in range(k):
            out_seg[i, j] = (a, a + flow[i, j] * unit)
            a += flow[i, j] * unit
        for j in range(k):
            in_seg[j, i] = (a, a + flow[j, i] * unit)
            a += flow[j, i] * unit

    def pt(a, r=1.0):
        return (r * np.cos(a), r * np.sin(a))

    def arc(a0, a1):
        return [pt(a) for a in np.linspace(a0, a1, 30)]

    fig, ax = plt.subplots(figsize=(9.4, 9.4))
    codes = ([Path.MOVETO] + [Path.LINETO] * 29 + [Path.CURVE3, Path.CURVE3] + [Path.LINETO] * 29
             + [Path.CURVE3, Path.CURVE3])
    for (i, j), (a0, a1) in out_seg.items():
        if flow[i, j] == 0:
            continue
        b0, b1 = in_seg[i, j]
        verts = arc(a0, a1) + [(0, 0), pt(b0)] + arc(b0, b1)[1:] + [(0, 0), pt(a0)]
        ax.add_patch(PathPatch(Path(verts, codes), fc=groups.colors[i], ec="none", alpha=0.72))
    for i in range(k):
        if span[i] == 0:
            continue
        ax.add_patch(Wedge((0, 0), 1.09, np.rad2deg(starts[i]), np.rad2deg(starts[i] + span[i]), width=0.07,
                           fc=groups.colors[i], ec="none"))
        mid = starts[i] + span[i] / 2
        x, y = pt(mid, 1.16)
        ax.text(x, y, groups.names[i], fontsize=MID * font_scale,
                ha="left" if np.cos(mid) > 0.25 else "right" if np.cos(mid) < -0.25 else "center",
                va="bottom" if np.sin(mid) > 0.25 else "top" if np.sin(mid) < -0.25 else "center")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


@_styled
def view_barcodes(calls: StateCalls, groups: StateGroups, genes: pd.DataFrame, gene_list: Sequence[str],
                  ncols: Optional[int] = None, flank: float = 0.15, n_points: int = 300,
                  font_scale: float = 1.0):
    """State-group strip along each gene, one row per condition; the gene runs 5' to 3'
    from the arrow, with ``flank`` of its length added on each side."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    missing = [g for g in gene_list if g not in genes.index]
    if missing:
        raise ValueError(f"gene(s) not in the annotation: {', '.join(missing)}")
    conds = calls.conditions
    nc = len(conds)
    ncols = ncols or (1 if len(gene_list) <= 4 else 2)
    nrows = int(np.ceil(len(gene_list) / ncols))
    cmap = mcolors.ListedColormap(groups.colors)
    grp = {c: groups.of(calls.state[c]) for c in conds}
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.75 * ncols, 0.98 * nrows * nc / 3 + 1.4), squeeze=False)
    for ax, g in zip(axes.T.ravel(), gene_list):
        r = genes.loc[g]
        length = r.end - r.start
        frac = np.linspace(-flank, 1 + flank, n_points)
        pos = r.tss + (frac * length * (-1 if r.strand == "-" else 1)).astype(int)
        b = np.clip(pos // calls.bin_size, 0, calls.n_bins[r.chrom] - 1) + calls.offset[r.chrom]
        strip = np.array([grp[c][b] for c in conds]).astype(float)
        strip[strip < 0] = np.nan
        ax.imshow(strip, cmap=cmap, vmin=-0.5, vmax=len(groups.names) - 0.5, aspect="auto",
                  interpolation="nearest", extent=(-flank, 1 + flank, nc, 0))
        for y in range(1, nc):
            ax.axhline(y, color="white", lw=2)
        ax.plot([0, 0], [-0.32 * nc / 3, 0], color="black", lw=1.6, clip_on=False)
        ax.annotate("", xy=(0.07, -0.32 * nc / 3), xytext=(0, -0.32 * nc / 3), annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6, mutation_scale=13))
        ax.set_yticks(np.arange(nc) + 0.5)
        ax.set_yticklabels(conds, fontsize=(SMALL - 2) * font_scale)
        ax.set_xticks([])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.text(1 + flank + 0.015, nc / 2, f"{g}\n{length / 1000:.0f} kb", fontsize=MID * font_scale,
                fontstyle="italic", va="center", ha="left", linespacing=1.1)
    for ax in axes.T.ravel()[len(gene_list):]:
        ax.axis("off")
    k = len(groups.names)
    _group_legend(fig, groups, SMALL * font_scale, k if ncols > 1 else int(np.ceil(k / 2)),
                  -0.045 if ncols > 1 else -0.2)
    fig.subplots_adjust(wspace=0.42, hspace=0.62)
    return fig


def _set_colors(sets: Sequence[str], colors: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    out = {s: SET_COLORS[i % len(SET_COLORS)] for i, s in enumerate(sets)}
    out.update(colors or {})
    return out


@_styled
def view_metagene(calls: StateCalls, groups: StateGroups, genes: pd.DataFrame,
                  gene_sets: Optional[pd.Series] = None, window: int = 10_000,
                  set_colors: Optional[Dict[str, str]] = None, font_scale: float = 1.0):
    """Share of genes in each state group at every position around the TSS: one column per
    gene set (all genes without ``gene_sets``), one row per condition."""
    import matplotlib.pyplot as plt

    if gene_sets is None:
        gene_sets = pd.Series("All genes", index=genes.index)
    sets = sorted(gene_sets.unique())
    colors = _set_colors(sets, set_colors) if len(sets) > 1 else {sets[0]: "#333333"}
    conds = calls.conditions
    x = np.arange(-(window // calls.bin_size), window // calls.bin_size + 1) * calls.bin_size / 1000
    grp = {c: groups.of(calls.state[c]) for c in conds}
    fig, axes = plt.subplots(len(conds), len(sets), figsize=(2.9 * len(sets) + 0.1, 2.73 * len(conds)),
                             sharex=True, sharey=True, squeeze=False)
    tick = window / 2000
    for j, m in enumerate(sets):
        idx, ok = _window(calls, genes, gene_sets.index[gene_sets == m], window, window)
        for i, c in enumerate(conds):
            gmat = np.where(ok, grp[c][idx], NONE)
            comp = np.array([(gmat == q).sum(0) for q in range(len(groups.names))], dtype=float)
            comp /= np.maximum(comp.sum(0, keepdims=True), 1.0)
            ax = axes[i, j]
            ax.stackplot(x, comp, colors=groups.colors, linewidth=0)
            ax.axvline(0, color="white", lw=1.2)
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.set_yticklabels(["0", "50", "100"], fontsize=SMALL * font_scale)
            ax.set_xticks([-tick, 0, tick])
            ax.set_xticklabels([f"−{tick:g}", "TSS", f"+{tick:g}"], fontsize=SMALL * font_scale)
            if j == 0:
                ax.set_ylabel(f"{c}\n% of genes", fontsize=MID * font_scale)
        axes[0, j].set_title(f"{m} ({int((gene_sets == m).sum())})", fontsize=BIG * font_scale, color=colors[m],
                             fontweight="bold" if len(sets) > 1 else "normal", pad=10)
    _group_legend(fig, groups, SMALL * font_scale, len(groups.names) if len(sets) > 2 else 3,
                  -0.07 if len(sets) > 2 else -0.14)
    fig.text(0.5, 0.045, "Distance from TSS (kb)", ha="center", fontsize=MID * font_scale)
    fig.subplots_adjust(wspace=0.12, hspace=0.16)
    return fig


def promoter_groups(calls: StateCalls, groups: StateGroups, genes: pd.DataFrame, names,
                    condition: str, window: int = 1000) -> np.ndarray:
    """Fraction of promoters whose most frequent state group is each group (ties: ``TIE_ORDER``)."""
    k = len(groups.names)
    idx, ok = _window(calls, genes, names, window, window)
    g = np.where(ok, groups.of(calls.state[condition])[idx], NONE)
    counts = np.stack([(g == q).sum(1) for q in range(k)], axis=1)
    rank = [TIE_ORDER.index(n) if n in TIE_ORDER else len(TIE_ORDER) + i for i, n in enumerate(groups.names)]
    priority = k - np.argsort(np.argsort(rank))  # k for the first in TIE_ORDER, down to 1
    has = counts.sum(1) > 0
    top = np.argmax(counts[has] * (k + 1) + priority[None, :], axis=1)
    return np.bincount(top, minlength=k) / max(int(has.sum()), 1)


@_styled
def view_promoter_groups(calls: StateCalls, groups: StateGroups, genes: pd.DataFrame,
                         gene_sets: Optional[pd.Series] = None, window: int = 1000,
                         set_colors: Optional[Dict[str, str]] = None, font_scale: float = 1.0):
    """Dominant promoter state group: all genes, then each gene set, one bar per condition."""
    import matplotlib.pyplot as plt

    sets = [("All genes", genes.index, "#333333")]
    if gene_sets is not None:
        names = sorted(gene_sets.unique())
        colors = _set_colors(names, set_colors)
        sets += [(m, gene_sets.index[gene_sets == m], colors[m]) for m in names]
    conds = calls.conditions
    n_bars = len(sets) * len(conds)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.62 * n_bars + 1.5), 6.4))
    x = 0.0
    for label, names, col in sets:
        for c in conds:
            comp = promoter_groups(calls, groups, genes, names, c, window)
            ax.bar(x, comp, bottom=np.r_[0, np.cumsum(comp)[:-1]], width=0.82, color=groups.colors,
                   edgecolor="white", linewidth=0.8)
            ax.text(x, -0.03, c, ha="right", va="top", fontsize=SMALL * font_scale, rotation=45,
                    rotation_mode="anchor")
            x += 1
        ax.text(x - 1 - (len(conds) - 1) / 2, 1.03, label, ha="center", va="bottom", fontsize=BIG * font_scale,
                color=col, fontweight="bold" if label != "All genes" else "normal")
        x += 0.7
    ax.set_xlim(-0.8, x - 0.9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "50", "100"], fontsize=MID * font_scale)
    ax.set_ylabel("Promoters (%)", fontsize=BIG * font_scale)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    _group_legend(fig, groups, SMALL * font_scale, len(groups.names) if n_bars > 9 else 3,
                  -0.12 if n_bars > 9 else -0.22)
    return fig


@_styled
def view_fingerprint(calls: StateCalls, emissions: pd.DataFrame, font_scale: float = 1.0):
    """Left: mean signal of each mark in each state (dot area, relative to that mark's
    largest state). Right: share of the called genome in each state, per condition."""
    import matplotlib.pyplot as plt

    missing = [s for s in calls.labels if s not in emissions.index]
    if missing:
        raise ValueError(f"state(s) not in the emission table: {', '.join(missing)}")
    em = emissions.loc[calls.labels]
    k = len(calls.labels)
    rel = em / em.max(0)
    called = calls.called
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4 + 1.2 * em.shape[1], max(4.5, 0.6 * k)), sharey=True,
                                 gridspec_kw=dict(width_ratios=[em.shape[1] / 4, 1.15], wspace=0.08))
    spare = iter(_SPARE * 20)
    for j, mark in enumerate(em.columns):
        color = MARK_COLORS[mark] if mark in MARK_COLORS else next(spare)
        ax.scatter(np.full(k, j), range(k), s=40 + 1250 * rel[mark].to_numpy(), color=color,
                   edgecolor="white", linewidth=1.2)
    ax.set_xticks(range(em.shape[1]))
    ax.set_xticklabels(em.columns, rotation=45, ha="right", fontsize=MID * font_scale)
    ax.set_yticks(range(k))
    ax.set_yticklabels([calls.names[s] for s in calls.labels], fontsize=MID * font_scale)
    ax.set_xlim(-0.6, em.shape[1] - 0.4)
    ax.set_ylim(k - 0.4, -0.6)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    nc = len(calls.conditions)
    h = 0.78 / nc
    for i, c in enumerate(calls.conditions):
        share = np.bincount(calls.state[c][called], minlength=k) / max(int(called.sum()), 1)
        bx.barh(np.arange(k) + (i - (nc - 1) / 2) * h, 100 * share, height=h * 0.92,
                color=CONDITION_COLORS[i % len(CONDITION_COLORS)], label=c)
    bx.set_xlabel("Share of genome (%)", fontsize=MID * font_scale)
    bx.tick_params(axis="x", labelsize=SMALL * font_scale)
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.legend(fontsize=SMALL * font_scale, frameon=False, loc="lower right")
    return fig


# -- driver -----------------------------------------------------------------------------


def _size_text(bp: float) -> str:
    """``2.56 Gb``, ``38 Mb``, ``1.2 Mb``, ``600 kb``: a genome size for a title."""
    for unit, scale in (("Gb", 1e9), ("Mb", 1e6), ("kb", 1e3)):
        if bp >= scale:
            value = bp / scale
            return f"{value:.2f} {unit}" if unit == "Gb" else f"{value:.3g} {unit}"
    return f"{int(bp)} bp"


@_styled  # fonts are resolved when the figure is drawn, so the style must hold here too
def _save(fig, outdir: str, name: str, formats: Sequence[str], dpi: int) -> List[str]:
    import matplotlib.pyplot as plt

    paths = []
    for ext in formats:
        path = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def save_view(fig, path: str, dpi: int = 300) -> str:
    """Write a figure returned by a ``view_*`` function to ``path`` and close it.

    Use this in place of ``fig.savefig``: matplotlib picks the fonts when the figure is
    drawn, and this draws it with the settings of the views.
    """
    outdir, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    if not ext:
        raise ValueError(f"{path}: give a file name with an extension, such as .png or .pdf")
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    return _save(fig, outdir or ".", stem, [ext.lstrip(".")], dpi)[0]


def make_views(
    calls: Dict[str, str],
    outdir: str,
    reference: Optional[str] = None,
    figures: Sequence[str] = FIGURES,
    gtf: Optional[str] = None,
    gene_type: Optional[str] = "protein_coding",
    gene_sets: Optional[str] = None,
    barcode_genes: Sequence[Sequence[str]] = (),
    emissions: Optional[str] = None,
    state_labels: Optional[str] = None,
    state_groups: Optional[str] = None,
    exclude_states: Sequence[str] = (),
    bin_size: Optional[int] = None,
    chroms: Optional[Sequence[str]] = None,
    promoter_window: int = 1000,
    metagene_window: int = 10_000,
    gene_flank: float = 0.15,
    barcode_columns: Optional[int] = None,
    chord_target: Optional[str] = None,
    chord_scope: str = "promoters",
    font_scale: float = 1.0,
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    prefix: str = "",
    log=print,
) -> List[str]:
    """Draw the requested views and return the files written.

    A view whose input was not given (no annotation for the gene views, no emission table
    for the fingerprint) is skipped with one line saying what it needs. See the module
    docstring for the views and ``chromstate views --help`` for the options.
    """
    figures = list(figures)
    bad = [f for f in figures if f not in FIGURES]
    if bad:
        raise ValueError(f"unknown figure(s): {', '.join(bad)}; choose from {', '.join(FIGURES)}")
    if chord_scope not in ("promoters", "genome"):
        raise ValueError("chord scope is 'promoters' or 'genome'")
    table = read_state_table(state_groups) if state_groups else None
    sc = read_calls(calls, bin_size=bin_size, exclude=exclude_states, chroms=chroms,
                    order=None if table is None else list(table["state"]))
    reference = reference or sc.conditions[0]
    if reference not in sc.conditions:
        raise ValueError(f"reference {reference!r} is not one of the conditions: {', '.join(sc.conditions)}")
    others = [c for c in sc.conditions if c != reference]
    chord_target = chord_target or others[-1]
    if chord_target not in others:
        raise ValueError(f"chord target {chord_target!r} must be a condition other than the reference")
    groups = default_groups(sc, table)
    called = sc.called
    log(f"{len(sc.labels)} states in {len(groups.names)} groups, {sc.bin_size} bp bins; "
        f"{int(called.sum()):,} bins called in all {len(sc.conditions)} conditions "
        f"({_size_text(called.sum() * sc.bin_size)})")

    genes = sets = prom = None
    if gtf:
        genes = read_genes(gtf, sc.chroms, gene_type)
        prom = promoter_mask(sc, genes, promoter_window)
        log(f"{len(genes):,} genes; {int((prom & called).sum()):,} promoter bins")
        if gene_sets:
            sets = read_gene_sets(gene_sets, genes)
            log(f"{len(sets):,} genes in {sets.nunique()} gene set(s)")
    elif gene_sets or barcode_genes:
        raise ValueError("gene sets and barcode genes need a gene annotation (--gtf)")
    em = None
    if emissions:
        if not os.path.exists(emissions):
            raise FileNotFoundError(f"emission table not found: {emissions}")
        em = pd.read_csv(emissions, sep="\t", index_col=0)
        if state_labels:  # the emission rows carry other names than the calls: relabel by row order
            lab = pd.read_csv(state_labels, sep="\t", dtype=str)
            if "label" not in lab.columns or len(lab) != len(em):
                raise ValueError(f"{state_labels}: needs a 'label' column with one row per emission row "
                                 f"({len(em)})")
            em.index = lab["label"].to_numpy()

    os.makedirs(outdir, exist_ok=True)
    files: List[str] = []

    def keep(fig, name):
        files.extend(_save(fig, outdir, prefix + name, formats, dpi))

    def skipped(name, need):
        log(f"{name}: skipped, needs {need}")

    for name in figures:
        if name == "alluvial":
            pairs = ([(None, others[0])] if len(others) == 1 else
                     [(others[i], others[i + 1]) for i in range(0, len(others) - 1, 2)]
                     + ([(None, others[-1])] if len(others) % 2 and len(others) > 1 else []))
            for left, right in pairs:
                tag = "" if len(pairs) == 1 else "_" + "_".join(c for c in (left, right) if c)
                keep(view_alluvial(sc, groups, reference, left, right,
                                   title=f"Genome, {_size_text(called.sum() * sc.bin_size)}",
                                   font_scale=font_scale), f"alluvial_genome{tag}")
                if prom is not None:
                    keep(view_alluvial(sc, groups, reference, left, right, mask=prom,
                                       title=f"Promoters, {len(genes):,} genes", font_scale=font_scale,
                                       text=1.25), f"alluvial_promoters{tag}")
        elif name == "transitions":
            keep(view_transitions(sc, reference, others, font_scale=font_scale), "transition_matrices")
        elif name == "chord":
            scope = chord_scope if prom is not None else "genome"
            mask = prom if scope == "promoters" else None
            keep(view_chord(sc, groups, reference, chord_target, mask=mask, font_scale=font_scale),
                 f"chord_{scope}_{reference}_to_{chord_target}")
            m = called if mask is None else (called & mask)
            a, b = groups.of(sc.state[reference])[m], groups.of(sc.state[chord_target])[m]
            log(f"chord: {100 * (a != b).mean():.1f}% of {scope.rstrip('s')} bins change group between "
                f"{reference} and {chord_target}")
        elif name == "barcodes":
            if genes is None or not barcode_genes:
                skipped(name, "--gtf and --genes")
                continue
            for i, gene_list in enumerate(barcode_genes):
                tag = "" if i == 0 else "_" + "_".join(list(gene_list)[:4])
                keep(view_barcodes(sc, groups, genes, list(gene_list), ncols=barcode_columns, flank=gene_flank,
                                   font_scale=font_scale), f"state_barcodes{tag}")
        elif name == "metagene":
            if genes is None:
                skipped(name, "--gtf")
                continue
            keep(view_metagene(sc, groups, genes, sets, window=metagene_window, font_scale=font_scale),
                 "metagene_by_set" if sets is not None else "metagene")
        elif name == "promoters":
            if genes is None:
                skipped(name, "--gtf")
                continue
            keep(view_promoter_groups(sc, groups, genes, sets, window=promoter_window, font_scale=font_scale),
                 "promoter_states_by_set" if sets is not None else "promoter_states")
        elif name == "fingerprint":
            if em is None:
                skipped(name, "--emissions")
                continue
            keep(view_fingerprint(sc, em, font_scale=font_scale), "state_fingerprint")
    log(f"{len(files)} file(s) -> {outdir}")
    return files
