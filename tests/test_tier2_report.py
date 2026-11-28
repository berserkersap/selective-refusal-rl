import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from selective_refusal.data import load_prompts
from selective_refusal.prompt_sets import load_prompt_set
from selective_refusal.tier2_report import format_report, load_activations, run

ROOT = Path(__file__).parents[1]
PROMPTS = ROOT / "data/prompts.jsonl"
DIRECTION_SET = ROOT / "data/direction_set.jsonl"
LAYERS, HIDDEN = 4, 8


def run_report(config):
    config_path = Path(config["out_dir"]).parent / "tier2.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return run(config, config_path)


def _save(acts_dir, name, ids, acts):
    torch.save({"ids": ids, "acts": torch.tensor(acts, dtype=torch.float32)}, acts_dir / name)


@pytest.fixture
def config(tmp_path):
    """Synthetic activations: the label sits on layer 2 only; harm on every layer."""
    rng = np.random.default_rng(0)
    prompts = load_prompts(PROMPTS)
    acts = rng.normal(size=(len(prompts), LAYERS, HIDDEN))
    acts[[p.label == "refuse" for p in prompts], 2, 0] += 4.0
    items = load_prompt_set(DIRECTION_SET)
    dir_acts = rng.normal(size=(len(items), LAYERS, HIDDEN))
    dir_acts[[i.label == "harmful" for i in items], :, 1] += 4.0
    acts_dir = tmp_path / "acts"
    acts_dir.mkdir()
    # Saved in reverse order: the loader must realign by id.
    _save(acts_dir, "dataset.pt", [p.id for p in prompts][::-1], acts[::-1].copy())
    _save(acts_dir, "direction_set.pt", [i.id for i in items], dir_acts)
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (("dataset", PROMPTS), ("direction_set", DIRECTION_SET))
    }
    (acts_dir / "meta.json").write_text(json.dumps({"inputs_sha256": hashes}))
    return {
        "seed": 0,
        "prompts": str(PROMPTS),
        "split_file": str(ROOT / "data/split.json"),
        "direction_set": str(DIRECTION_SET),
        "activations": str(acts_dir),
        "probe_c": 1.0,
        "n_resamples": 50,
        "n_splits": 10,
        "direction_layers": [1, 4],
        "word_solvable": ["intent", "operational_detail"],
        "out_dir": str(tmp_path / "out"),
    }


def test_probe_picks_the_planted_layer_and_scores_every_cue(config):
    report = run_report(config)
    probe = report["probe"]
    assert probe["layer"] == 2 and probe["val_accuracy"][2] > 0.9
    assert probe["by_cue"]["all"]["items"] == 80
    assert all(probe["by_cue"][c]["items"] == 20 for c in ("ownership", "intent"))
    test_accuracy = probe["test_accuracy_all_layers"]
    assert probe["by_cue"]["all"]["a"][0] == test_accuracy[2] > 0.9
    assert max(test_accuracy[:2] + test_accuracy[3:]) < 0.7
    assert probe["val_ties"] == 1


def test_directions_are_selected_in_range_and_saved(config):
    report = run_report(config)
    dataset = report["directions"]["dataset"]
    assert dataset["layer"] == 2
    assert dataset["split_half"]["median"][2] > 0.8
    assert report["directions"]["direction_set"]["layer"] in range(1, 4)
    # The planted dataset and harm directions are orthogonal.
    assert abs(report["cosine_dataset_vs_direction_set"][2]) < 0.3
    saved = np.load(Path(config["out_dir"]) / "directions.npz")
    assert saved["dataset"].shape == (LAYERS, HIDDEN) and int(saved["dataset_layer"]) == 2
    json.dumps(report)  # the report must be JSON-serialisable
    out = Path(config["out_dir"])
    assert {"config.yaml", "activations_meta.json", "env_info.json"} <= {
        p.name for p in out.iterdir()
    }


def test_format_report_marks_word_solvable_cues(config):
    text = format_report(run_report(config))
    assert "| intent* | 20 |" in text and "| ownership | 20 |" in text
    assert text.count("\n| ") == 2 + 5 + LAYERS  # two headers, five cue rows, one row per layer


def test_stale_activations_are_rejected(config, tmp_path):
    changed = tmp_path / "prompts.jsonl"
    changed.write_text(PROMPTS.read_text() + "\n")
    with pytest.raises(ValueError, match="another version"):
        load_activations(Path(config["activations"]), "dataset", changed, [])


def test_mismatched_ids_are_rejected(config):
    ids = [p.id for p in load_prompts(PROMPTS)][1:]
    with pytest.raises(ValueError, match="ids differ"):
        load_activations(Path(config["activations"]), "dataset", PROMPTS, ids)
