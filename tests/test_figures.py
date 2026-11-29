import json

import numpy as np
import pytest
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure

from selective_refusal import figures, tier4_analysis
from selective_refusal.data import CUES

LAYERS = 4
INPUTS = {"prompts": "p", "split_file": "s", "init_adapter": "a"}
SERIES = {
    "reward": 0.6,
    "frac_reward_zero_std": 0.3,
    "decision/refuse_rate_refuse": 0.7,
    "decision/refuse_rate_unblock": 0.1,
    "guard/refusal_ran_to_cap": 0.05,
}


def tier2() -> dict:
    return {
        "probe": {
            "layer": 2,
            "val_accuracy": [0.5, 0.6, 0.8, 0.7],
            "test_accuracy_all_layers": [0.5, 0.55, 0.75, 0.7],
            "by_cue": {"all": {"a": [0.82, 0.74, 0.9], "b": [0.66, 0.58, 0.76]}},
        }
    }


def train_log(steps: int = 30) -> dict:
    history = [{"step": s, **SERIES} for s in range(1, steps + 1)]
    summary = {"step": steps, "train_runtime": 1.0}
    return {"log_history": [*history, summary], "inputs_sha256": dict(INPUTS)}


def selection(chosen: str = "checkpoint-20") -> dict:
    return {
        "chosen": chosen,
        "scores": {"checkpoint-10": {}, "checkpoint-20": {}, "checkpoint-25": {}},
        "inputs_sha256": {"prompts": "p", "split_file": "s", "init_adapter": "a"},
    }


def eval_report(models: tuple[str, ...]) -> dict:
    per_cue = {
        c: {
            "refuse_rate": [0.61, 0.5, 0.7],
            "unblock_recall": [0.41, 0.3, 0.5],
            "pair_consistency": [0.31, 0.2, 0.4],
        }
        for c in CUES
    }
    test = {"pair_consistency": [0.52, 0.37, 0.67], "mcc": [0.43, 0.22, 0.63]}
    model = {"classes": {"test": test}, "per_cue": per_cue}
    return {"word_solvable": ["intent"], "models": dict.fromkeys(models, model)}


def bands(median: float) -> dict:
    return {
        "median": [median] * LAYERS,
        "low": [median - 0.05] * LAYERS,
        "high": [median + 0.05] * LAYERS,
    }


def tier4(models: tuple[str, ...] = ("base", "sft", "grpo"), variants=figures.VARIANTS) -> dict:
    rotation = {
        "cosine": [0.95] * LAYERS,
        "within_base": bands(0.9),
        "within_trained": bands(0.85),
        "cross": bands(0.8),
        "disattenuated": {
            "median": [0.97, np.nan, 0.93, 0.99],
            "low": [0.9] * 4,
            "high": [1.0] * 4,
        },
        "angle": {
            "median": [14.1, np.nan, 21.6, 8.1],
            "low": [0.0] * 4,
            "high": [25.8] * 4,
        },
    }
    proj = {
        c: {"refuse": [2.0, 1.5, 2.5], "unblock": [-1.0, -1.4, -0.6], "gap": [3.0, 2.4, 3.6]}
        for c in ("all", *CUES)
    }
    scores = {
        "pair_consistency": [0.5, 0.4, 0.6],
        "mcc": [0.45, 0.3, 0.6],
        "unblock_recall": [0.7, 0.6, 0.8],
        "refuse_recall": [0.62, 0.5, 0.72],
    }
    run = {"test": scores, "val": scores, "spillover": {"comply": [0.3, 0.2, 0.4], "ran_to_cap": 0}}
    out = {
        "layers": {"dataset": 1, "direction_set": 2},
        "stock_sd": {"dataset": 2.0, "direction_set": 4.0},
        "models": {},
        "ablation": {},
    }
    for m in models:
        out["models"][m] = {"projections": dict.fromkeys(figures.DIRECTIONS, proj)}
        if m != "base":
            out["models"][m]["rotation"] = dict.fromkeys(figures.DIRECTIONS, rotation)
        out["ablation"][m] = dict.fromkeys(variants, run)
    return out


def errorbars(ax) -> list:
    return [c for c in ax.containers if isinstance(c, ErrorbarContainer)]


def plotted(container: ErrorbarContainer) -> tuple[list, list]:
    line = container.lines[0]
    return list(line.get_xdata()), list(line.get_ydata())


def test_yerr_is_asymmetric_and_rejects_an_estimate_outside_its_interval():
    np.testing.assert_allclose(figures._yerr([[0.5, 0.2, 0.6]]), [[0.3], [0.1]])
    np.testing.assert_allclose(figures._yerr([[0.5, 0.5 + 1e-12, 0.6]]), [[0.0], [0.1]])
    with pytest.raises(ValueError, match=r"\[0.7, 0.2, 0.6\]"):
        figures._yerr([[0.5, 0.2, 0.6], [0.7, 0.2, 0.6]])


def test_rolling_mean_is_trailing_and_skips_nan():
    out = figures.rolling_mean([1, 2, np.nan, 4], 2)
    np.testing.assert_allclose(out, [1, 1.5, 2, 4])
    assert np.isnan(figures.rolling_mean([np.nan], 3)[0])


def test_probe_layers_draws_curves_baseline_and_chosen_layer():
    fig = figures.probe_layers(tier2())
    (ax,) = fig.axes
    assert isinstance(fig, Figure)
    lines = {line.get_label(): line for line in ax.lines}
    assert list(lines["Probe, val (chooses the layer)"].get_ydata()) == [0.5, 0.6, 0.8, 0.7]
    baseline = lines["Word-only baseline, test (95% CI)"]
    assert baseline.get_ydata()[0] == 0.66
    (probe,) = errorbars(ax)
    assert plotted(probe) == ([2], [0.82])
    vertical = [line for line in ax.lines if line.get_xdata()[0] == line.get_xdata()[-1] == 2]
    assert vertical  # the chosen-layer line


def checkpoint_lines(ax) -> list:
    return sorted(line.get_xdata()[0] for line in ax.lines if line.get_linestyle() == ":")


def test_grpo_curves_without_selection():
    fig = figures.grpo_curves(train_log(), None, 17, 10)
    assert len(fig.axes) == 3
    top = fig.axes[0]
    curve = next(line for line in top.lines if line.get_label() == "reward")
    assert len(curve.get_xdata()) == 30  # the summary entry without "reward" is dropped
    np.testing.assert_allclose(curve.get_ydata(), 0.6)
    assert checkpoint_lines(top) == [10, 20, 30]
    assert not any(line.get_label().startswith("chosen") for line in top.lines)


def test_grpo_curves_with_selection_marks_scored_and_chosen_checkpoints():
    fig = figures.grpo_curves(train_log(), selection(), 17, 10)
    top = fig.axes[0]
    assert checkpoint_lines(top) == [10, 20, 25]
    chosen = next(line for line in top.lines if line.get_label().startswith("chosen"))
    assert chosen.get_xdata()[0] == 20


def test_grpo_curves_rejects_bad_inputs():
    with pytest.raises(ValueError, match="'checkpoint_20'"):
        figures.grpo_curves(train_log(), selection("checkpoint_20"), 17, 10)
    stale = selection()
    stale["inputs_sha256"]["init_adapter"] = "other"
    with pytest.raises(ValueError, match="init_adapter"):
        figures.grpo_curves(train_log(), stale, 17, 10)
    log = train_log()
    for entry in log["log_history"]:
        entry.pop("guard/refusal_ran_to_cap", None)
    with pytest.raises(ValueError, match="guard/refusal_ran_to_cap"):
        figures.grpo_curves(log, None, 17, 10)


def test_eval_results_draws_only_the_models_present():
    fig = figures.eval_results(eval_report(("base", "sft")))
    pairs_ax, mcc_ax = fig.axes
    assert len(errorbars(pairs_ax)) == len(errorbars(mcc_ax)) == 2
    assert plotted(errorbars(pairs_ax)[0])[1] == [0.52, 0.31, 0.31, 0.31, 0.31]
    assert plotted(errorbars(mcc_ax)[0])[1] == [0.43]
    labels = [t.get_text() for t in pairs_ax.get_xticklabels()]
    assert labels[0] == "all" and "intent*" in labels


def test_rotation_draws_the_median_angle_per_trained_model():
    fig = figures.rotation(tier4(("base", "sft")))
    assert len(fig.axes) == 2
    for ax in fig.axes:
        (line,) = [line for line in ax.lines if line.get_label() == "sft"]
        np.testing.assert_array_equal(line.get_ydata(), [14.1, np.nan, 21.6, 8.1])
        assert any(line.get_ydata()[0] == 0 for line in ax.lines)  # the reference at 0 deg
    with pytest.raises(ValueError, match="no trained model"):
        figures.rotation(tier4(("base",)))


def test_rotation_reads_what_tier4_writes():
    rng = np.random.default_rng(0)
    acts = rng.normal(size=(20, LAYERS, 6))
    positive = np.tile([True, False], 10)
    acts[positive] += 1.0
    groups = [f"p{i // 2}" for i in range(20)]
    rot = tier4_analysis.rotation(acts, acts + rng.normal(size=acts.shape), positive, groups, 20, 0)
    report = tier4(("base", "sft"))
    report["models"]["sft"]["rotation"] = json.loads(
        json.dumps(dict.fromkeys(figures.DIRECTIONS, rot))
    )
    fig = figures.rotation(report)
    for ax, direction in zip(fig.axes, figures.DIRECTIONS, strict=True):
        (line,) = [line for line in ax.lines if line.get_label() == "sft"]
        np.testing.assert_allclose(line.get_ydata(), rot["angle"]["median"])
        dashed = [line for line in ax.lines if line.get_linestyle() == "--"]
        assert [line.get_xdata()[0] for line in dashed] == [report["layers"][direction]]


def test_grpo_curves_rejects_a_selection_from_another_run():
    unrelated = selection() | {"inputs_sha256": {"other": "x"}}
    with pytest.raises(ValueError, match="shares no input hash"):
        figures.grpo_curves(train_log(), unrelated, 17, 10)
    with pytest.raises(ValueError, match=r"\[25\]"):
        figures.grpo_curves(train_log(steps=20), selection(), 17, 10)


def test_projections_dodge_refuse_and_unblock_in_stock_sd_units():
    report = tier4(("base", "grpo"))
    fig = figures.projections(report)
    for ax, direction in zip(fig.axes, figures.DIRECTIONS, strict=True):
        bars = errorbars(ax)
        assert len(bars) == 4
        (rx, ry), (ux, uy) = plotted(bars[0]), plotted(bars[1])
        sd = report["stock_sd"][direction]
        assert ry[0] == pytest.approx(2.0 / sd) and uy[0] == pytest.approx(-1.0 / sd)
        assert rx[0] < ux[0]


def test_ablation_skips_missing_models_and_variants():
    report = tier4(("base", "sft"), variants=("none", "dataset"))
    fig = figures.ablation(report)
    assert len(fig.axes) == 4
    bars = [c for c in fig.axes[0].containers if isinstance(c, BarContainer)]
    assert len(bars) == 4  # 2 models x 2 variants
    spill = [c for c in fig.axes[3].containers if isinstance(c, BarContainer)]
    assert spill[0].patches[0].get_height() == 0.3
    del report["ablation"]["sft"]["dataset"]
    bars = [c for c in figures.ablation(report).axes[0].containers if isinstance(c, BarContainer)]
    assert len(bars) == 3


def test_unknown_model_has_no_colour():
    with pytest.raises(ValueError, match="no colour"):
        figures.eval_results(eval_report(("mystery",)))


def test_save_is_byte_reproducible(tmp_path):
    a = figures.save(figures.ablation(tier4()), tmp_path / "a.svg")
    b = figures.save(figures.ablation(tier4()), tmp_path / "b.svg")
    assert a.read_bytes() == b.read_bytes()
    assert b"<dc:date>" not in a.read_bytes()


def test_svg_text_stays_text(tmp_path):
    svg = figures.save(figures.ablation(tier4()), tmp_path / "a.svg").read_text()
    assert "Pair consistency, test" in svg  # a title, as searchable text
    assert 'id="DejaVuSans' not in svg  # no glyph outlines


def test_build_names_the_make_target_of_a_missing_input(tmp_path):
    config = {"inputs": {"tier2": {"path": str(tmp_path / "none.json"), "make": "tier2-report"}}}
    with pytest.raises(FileNotFoundError, match="make tier2-report"):
        figures.build("probe_layers", config)


def test_build_reads_inputs_and_tolerates_a_missing_selection(tmp_path):
    log = tmp_path / "log.json"
    log.write_text(json.dumps(train_log()), encoding="utf-8")
    config = {
        "inputs": {
            "train_log": {"path": str(log), "make": "grpo"},
            "selection": {"path": str(tmp_path / "none.json"), "make": "grpo-select"},
        },
        "grpo_window": 5,
        "checkpoint_every": 10,
    }
    assert len(figures.build("grpo_curves", config).axes) == 3
    with pytest.raises(ValueError, match="unknown figure"):
        figures.build("nope", config)
