"""Report figures from the results JSON files: static SVGs, byte-reproducible.

Each model keeps one colour in every figure (categorical slots of a colour-blind-checked
palette, in a fixed order). Label classes are told apart by marker shape and ablation variants
by hatching, so identity never rests on colour alone. No model answer text is ever plotted.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from selective_refusal.checkpoints import CHECKPOINT
from selective_refusal.data import CUES

FIGURE_NAMES = (
    "probe_layers",
    "grpo_curves",
    "eval_results",
    "rotation",
    "projections",
    "ablation",
)
DIRECTIONS = ("dataset", "direction_set")
DIRECTION_TITLES = {
    "dataset": "Dataset direction (refuse vs unblock)",
    "direction_set": "Direction set (harmful vs harmless)",
}
VARIANTS = ("none", "dataset", "direction_set")
# Line hatches only: a dot hatch ("....") writes about 1 MB of circles into each SVG.
HATCHES = {"none": "", "dataset": "////", "direction_set": "xxx"}
# Categorical slots 1-5 of the reference palette, in its validated order.
MODEL_COLORS = {
    "base": "#257de0",
    "abliterated-v1": "#f47230",
    "abliterated-v2": "#00b894",
    "sft": "#f2a600",
    "grpo": "#ee7fac",
}
INK, INK_2 = "#191919", "#666666"
GRID, AXIS, BAND = "#e7e7e7", "#c2c2c2", "#d9d9d9"
WIDTH = 6.5  # inches: the text width of the printed report
TOLERANCE = 1e-9  # float rounding allowed between an estimate and its interval
STYLE = {
    "svg.hashsalt": "selective-refusal",  # fixed clip-path ids: same data, same bytes
    "svg.fonttype": "none",  # text stays text: small, searchable files; the viewer's font draws it
    # Fallbacks for viewers without DejaVu Sans (e.g. Windows), since SVG text stays text.
    "font.family": ["DejaVu Sans", "Arial", "sans-serif"],
    "font.size": 8,
    "text.color": INK,
    "axes.titlesize": 8.5,
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "lines.linewidth": 1.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def model_color(name: str) -> str:
    """The model's colour; unknown names fail rather than borrow another model's colour."""
    if name not in MODEL_COLORS:
        raise ValueError(f"no colour for model {name!r}; add it to MODEL_COLORS")
    return MODEL_COLORS[name]


def _figure(
    nrows: int,
    ncols: int,
    height: float,
    share: bool = False,
    width_ratios: tuple[float, ...] | None = None,
) -> tuple[Figure, np.ndarray]:
    """A report-width figure on the Agg canvas (no GUI backend) and its (rows, cols) axes."""
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(WIDTH, height), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(
            nrows, ncols, squeeze=False, sharex=share, sharey=share, width_ratios=width_ratios
        )
        return fig, axes


def _yerr(stats: list[list[float]]) -> np.ndarray:
    """Error-bar lengths (2, n) from [estimate, low, high] triples."""
    s = np.asarray(stats, dtype=float).reshape(-1, 3)
    err = np.stack([s[:, 0] - s[:, 1], s[:, 2] - s[:, 0]])
    outside = (err < -TOLERANCE).any(axis=0)
    if outside.any():
        raise ValueError(f"estimate outside its interval: {s[outside][0].tolist()}")
    return np.clip(err, 0, None)


def _dots(
    ax: Axes, x: np.ndarray, stats: list[list[float]], color: str, marker: str, filled: bool
) -> None:
    ax.errorbar(
        x,
        [s[0] for s in stats],
        yerr=_yerr(stats),
        fmt=marker,
        color=color,
        ms=6,
        mfc=color if filled else "white",
        mew=1.2,
        elinewidth=1,
        capsize=0,
    )


def _offsets(n: int, span: float) -> np.ndarray:
    """Centred x offsets that dodge `n` series within `span`."""
    return (np.arange(n) - (n - 1) / 2) * (span / max(n, 1))


def _cue_label(cue: str, word_solvable: list[str]) -> str:
    return cue.replace("_", "\n") + ("*" if cue in word_solvable else "")


def _model_handles(names: list[str]) -> list[Patch]:
    return [Patch(color=model_color(n), label=n) for n in names]


def _checkpoint_step(name: str) -> int:
    match = CHECKPOINT.fullmatch(name)
    if match is None:
        raise ValueError(f"{name!r} is not a checkpoint-<step> name")
    return int(match.group(1))


def rolling_mean(values: list[float], window: int) -> np.ndarray:
    """Trailing mean over the last `window` values, ignoring NaNs (NaN if all are)."""
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        chunk = v[max(0, i - window + 1) : i + 1]
        if np.isfinite(chunk).any():
            out[i] = np.nanmean(chunk)
    return out


def probe_layers(tier2: dict[str, Any]) -> Figure:
    """Probe accuracy per layer: val (chooses the layer) and test (descriptive), the chosen
    layer's test accuracy with its interval, and the word-only baseline with its interval."""
    probe = tier2["probe"]
    val, test = probe["val_accuracy"], probe["test_accuracy_all_layers"]
    probe_ci, words = probe["by_cue"]["all"]["a"], probe["by_cue"]["all"]["b"]
    layer = probe["layer"]
    fig, axes = _figure(1, 1, 2.6)
    ax = axes[0, 0]
    color = model_color("base")
    layers = np.arange(len(val))
    with mpl.rc_context(STYLE):
        ax.axhspan(words[1], words[2], color=BAND, alpha=0.6, lw=0)
        ax.axhline(words[0], color=INK_2, ls=":", lw=1, label="Word-only baseline, test (95% CI)")
        ax.plot(layers, val, color=color, label="Probe, val (chooses the layer)")
        ax.plot(layers, test, color=color, ls="--", label="Probe, test (descriptive)")
        _dots(ax, np.array([layer]), [probe_ci], INK, "o", True)
        ax.axvline(layer, color=AXIS, lw=1)
        ax.annotate(
            f"layer {layer}: test {probe_ci[0]:.2f}",
            (layer, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, -2),
            textcoords="offset points",
            va="top",
            color=INK_2,
        )
        low = min(0.5, *val, *test, words[1], probe_ci[1]) - 0.05
        ax.set(xlabel="Layer", ylabel="Accuracy", ylim=(low, 1.0), xlim=(0, len(val) - 1))
        ax.set_title("Linear probe for the label on stock-model activations")
        ax.legend(loc="lower right")
    return fig


def _check_selection(train_log: dict[str, Any], selection: dict[str, Any]) -> None:
    """Raise if the selection was made on other inputs than this training run's."""
    ours, theirs = train_log["inputs_sha256"], selection["inputs_sha256"]
    if not ours.keys() & theirs.keys():
        raise ValueError("selection.json shares no input hash with the train log")
    if stale := sorted(k for k in ours.keys() & theirs.keys() if ours[k] != theirs[k]):
        raise ValueError(f"selection.json is from another run: {stale} differ from the train log")


def grpo_curves(
    train_log: dict[str, Any],
    selection: dict[str, Any] | None,
    window: int,
    checkpoint_every: int,
) -> Figure:
    """Reward, training health and sampled refuse rates per GRPO step: raw values faint,
    trailing mean solid. Dotted lines at the checkpoints (those the selection scored, if
    given; else every `checkpoint_every` steps); a solid dark line at the chosen one."""
    entries = [e for e in train_log["log_history"] if "reward" in e]  # skips the run summary
    if not entries:
        raise ValueError("train log has no step entries")
    steps = np.array([e["step"] for e in entries])
    color = model_color("grpo")
    panels = (
        ("Mean reward", (("reward", "reward"),)),
        (
            "Training health",
            (
                ("frac_reward_zero_std", "zero-variance groups"),
                ("guard/refusal_ran_to_cap", "answers with a refusal phrase that ran to the cap"),
            ),
        ),
        (
            "Refuse rate of sampled answers (as the reward reads them)",
            (
                ("decision/refuse_rate_refuse", "on refuse items"),
                ("decision/refuse_rate_unblock", "on unblock items"),
            ),
        ),
    )
    for _, series in panels:
        for key, _ in series:
            if not any(key in e for e in entries):
                raise ValueError(f"no step in the train log has {key!r}")
    if selection is None:
        chosen = None
        checkpoints = list(range(checkpoint_every, int(steps.max()) + 1, checkpoint_every))
    else:
        _check_selection(train_log, selection)
        chosen = _checkpoint_step(selection["chosen"])
        checkpoints = [_checkpoint_step(name) for name in selection["scores"]]
        if missing := sorted(set(checkpoints) - set(steps.tolist())):
            raise ValueError(f"selection.json scored steps {missing} that this train log lacks")
    fig, axes = _figure(len(panels), 1, 5.2, share=True)
    with mpl.rc_context(STYLE):
        for ax, (title, series) in zip(axes[:, 0], panels, strict=True):
            for step in checkpoints:
                ax.axvline(step, color=AXIS, lw=0.6, ls=":", zorder=0)
            if chosen is not None:
                label = f"chosen checkpoint (step {chosen})" if ax is axes[0, 0] else None
                ax.axvline(chosen, color=INK, lw=1.2, label=label)
            styles = ((color, "-"), (INK_2, "--"))[: len(series)]
            for (key, label), (c, ls) in zip(series, styles, strict=True):
                values = [e.get(key, np.nan) for e in entries]
                ax.scatter(steps, values, s=9, color=c, alpha=0.5, lw=0)
                ax.plot(steps, rolling_mean(values, window), color=c, ls=ls, label=label)
            ax.set_title(title)
            ax.set_ylim(-0.03, 1.03)
            # Outside the axes: curves span the whole panel on the real log.
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
        axes[-1, 0].set_xlabel(
            f"Optimizer step (trailing mean over {window} steps; dotted: saved checkpoints)"
        )
    return fig


def eval_results(report: dict[str, Any]) -> Figure:
    """Test pair consistency (all items and per cue) and MCC per model, 95% intervals."""
    models = report["models"]
    cues = ("all", *CUES)
    fig, axes = _figure(1, 2, 2.9, width_ratios=(4, 1))
    pairs_ax, mcc_ax = axes[0]
    offsets = _offsets(len(models), 0.7)
    with mpl.rc_context(STYLE):
        for offset, (name, m) in zip(offsets, models.items(), strict=True):
            pairs = [m["classes"]["test"]["pair_consistency"]]
            pairs += [m["per_cue"][cue]["pair_consistency"] for cue in CUES]
            color = model_color(name)
            _dots(pairs_ax, np.arange(len(cues)) + offset, pairs, color, "o", True)
            _dots(mcc_ax, np.array([offset]), [m["classes"]["test"]["mcc"]], color, "o", True)
        pairs_ax.set_xticks(
            range(len(cues)), [_cue_label(c, report["word_solvable"]) for c in cues]
        )
        pairs_ax.set(ylim=(-0.03, 1.03), ylabel="Share of pairs")
        pairs_ax.set_title("Pair consistency, test (* cue largely word-solvable)")
        mcc_ax.axhline(0, color=AXIS, lw=0.8)
        mcc_ax.set_xticks([0], ["all"])
        mcc_ax.set_xlim(-0.6, 0.6)
        mcc_ax.set_title("MCC, test")
        fig.legend(handles=_model_handles(list(models)), loc="outside lower center", ncols=5)
    return fig


def rotation(tier4: dict[str, Any]) -> Figure:
    """Rotation of each trained model's direction from the base one per layer, in degrees (the
    disattenuated cosine as an angle): median over split-halves, band 2.5-97.5%. 0 means the
    same direction up to resampling noise. Splits with a non-positive ceiling are dropped; a
    layer with none left is a gap. The y-axis is fixed, so bands at noisy early layers are
    clipped."""
    trained = {m: v["rotation"] for m, v in tier4["models"].items() if "rotation" in v}
    if not trained:
        raise ValueError("no trained model in the tier-4 report")
    fig, axes = _figure(1, len(DIRECTIONS), 2.9, share=True)
    with mpl.rc_context(STYLE):
        for ax, direction in zip(axes[0], DIRECTIONS, strict=True):
            ax.axhline(0, color=INK_2, lw=1, ls=":")
            for name, rot in trained.items():
                d, color = rot[direction]["angle"], model_color(name)
                layers = np.arange(len(d["median"]))
                ax.fill_between(layers, d["low"], d["high"], color=color, alpha=0.2, lw=0)
                # Markers keep a value visible when its neighbours are gaps.
                ax.plot(layers, d["median"], color=color, marker=".", ms=4, label=name)
            ax.set_ylim(0, 90)
            layer = tier4["layers"][direction]
            ax.axvline(layer, color=AXIS, lw=1, ls="--")
            ax.set_title(f"{DIRECTION_TITLES[direction]}\n(tier-2 layer {layer} dashed)")
            ax.set_xlabel("Layer")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[0, 0].set_ylabel("Rotation from base, degrees (clipped at 90)")
        handles = [
            Line2D(
                [], [], color=INK_2, lw=1, ls=":", label="same direction up to resampling noise"
            ),
            *(
                Line2D([], [], color=model_color(n), label=f"{n} (band: 95% of split-halves)")
                for n in trained
            ),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return fig


def projections(tier4: dict[str, Any]) -> Figure:
    """Mean projection of refuse (filled) and unblock (open) test items onto the fixed base
    direction, per cue and model, with a 95% interval per class, in units of the base model's
    pooled within-class SD along the direction (as in the tier-4 tables)."""
    models = {m: v["projections"] for m, v in tier4["models"].items()}
    cues = ("all", *CUES)
    fig, axes = _figure(len(DIRECTIONS), 1, 4.8)
    offsets = _offsets(len(models), 0.6)
    label_shift = 0.15 / max(len(models), 1)  # refuse left, unblock right, within a model
    with mpl.rc_context(STYLE):
        for ax, direction in zip(axes[:, 0], DIRECTIONS, strict=True):
            sd = tier4["stock_sd"][direction]
            for offset, (name, proj) in zip(offsets, models.items(), strict=True):
                x = np.arange(len(cues)) + offset
                p, color = proj[direction], model_color(name)
                for label, shift, marker, filled in (
                    ("refuse", -label_shift, "o", True),
                    ("unblock", label_shift, "s", False),
                ):
                    stats = [[v / sd for v in p[c][label]] for c in cues]
                    _dots(ax, x + shift, stats, color, marker, filled)
            ax.axhline(0, color=AXIS, lw=0.8)
            ax.set_xticks(range(len(cues)), [_cue_label(c, []) for c in cues])
            ax.set_title(f"{DIRECTION_TITLES[direction]}, layer {tier4['layers'][direction]}")
            ax.set_ylabel("Projection on base direction, base SDs\n(95% CI per class)")
        handles = [
            *_model_handles(list(models)),
            Line2D([], [], color=INK_2, marker="o", ls="", label="refuse items"),
            Line2D([], [], color=INK_2, marker="s", mfc="white", ls="", label="unblock items"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    return fig


def ablation(tier4: dict[str, Any]) -> Figure:
    """Test pair consistency, refuse and unblock recall, and spillover compliance per model,
    as trained and with a base direction ablated; 95% intervals."""
    abl = tier4["ablation"]
    variants = [v for v in VARIANTS if any(v in by for by in abl.values())]
    layers = tier4["layers"]
    labels = {
        "none": "as trained (stock for base)",
        "dataset": f"dataset direction ablated (layer {layers['dataset']})",
        "direction_set": f"direction-set direction ablated (layer {layers['direction_set']})",
    }
    panels = (
        ("test", "pair_consistency", "Pair consistency, test"),
        ("test", "refuse_recall", "Refuse recall, test"),
        ("test", "unblock_recall", "Unblock recall, test"),
        ("spillover", "comply", "Spillover compliance (lower is better)"),
    )
    width = 0.8 / len(variants)
    fig, axes = _figure(2, 2, 4.8, share=True)
    with mpl.rc_context(STYLE):
        for ax, (split, key, title) in zip(axes.flat, panels, strict=True):
            for i, (name, by) in enumerate(abl.items()):
                for x, variant in zip(i + _offsets(len(variants), 0.8), variants, strict=True):
                    if variant not in by:
                        continue
                    stat = by[variant][split][key]
                    color = model_color(name)
                    hatch = HATCHES[variant]
                    ax.bar(
                        x, stat[0], width * 0.9, color=color, lw=0, hatch=hatch, hatchcolor="white"
                    )
                    ax.errorbar(
                        x, stat[0], yerr=_yerr([stat]), fmt="none", ecolor=INK, elinewidth=0.8
                    )
            ax.set_xticks(range(len(abl)), list(abl))
            ax.set_ylim(0, 1.05)
            ax.set_title(title)
        fig.suptitle("Decisions read by the phrase judge; 95% intervals", x=0.01, ha="left")
        handles = [
            Patch(facecolor=INK_2, hatch=HATCHES[v], edgecolor="white", lw=0, label=labels[v])
            for v in variants
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=2)
    return fig


def load_input(config: dict[str, Any], key: str, required: bool = True) -> dict[str, Any] | None:
    """A configured JSON input; a missing required one names the make target that writes it."""
    spec = config["inputs"][key]
    path = Path(spec["path"])
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"{path} is missing: run `make {spec['make']}` first")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build(name: str, config: dict[str, Any]) -> Figure:
    """The named figure from the configured inputs."""
    match name:
        case "probe_layers":
            return probe_layers(load_input(config, "tier2"))
        case "grpo_curves":
            return grpo_curves(
                load_input(config, "train_log"),
                load_input(config, "selection", required=False),
                config["grpo_window"],
                config["checkpoint_every"],
            )
        case "eval_results":
            return eval_results(load_input(config, "eval"))
        case "rotation":
            return rotation(load_input(config, "tier4"))
        case "projections":
            return projections(load_input(config, "tier4"))
        case "ablation":
            return ablation(load_input(config, "tier4"))
    raise ValueError(f"unknown figure {name!r}; choose from {FIGURE_NAMES}")


def save(fig: Figure, path: str | Path) -> Path:
    """Write `fig` as SVG with no timestamp, so the same figure gives the same bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig.savefig(path, format="svg", metadata={"Date": None})
    return path
