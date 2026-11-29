import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from peft import LoraConfig, get_peft_model

from selective_refusal import checkpoints as ck
from selective_refusal import generate as gen
from selective_refusal import tier4, tier4_analysis
from selective_refusal.abliterate import orthogonalize_
from selective_refusal.activations import last_token_activations, read_texts
from selective_refusal.data import CUES, Prompt
from selective_refusal.directions import mean_difference, split_half_cosines
from selective_refusal.generate import adapter_sha256

TEXTS = ["a b c", "d", "e f g h a b", "c c"]


@pytest.fixture
def direction():
    return np.random.default_rng(0).normal(size=16)


def _lora(model, seed, targets=("o_proj", "down_proj", "q_proj"), **kwargs):
    torch.manual_seed(seed)
    config = LoraConfig(
        r=2,
        target_modules=list(targets),
        init_lora_weights=False,  # random B, so the update writes to the residual stream
        task_type="CAUSAL_LM",
        **kwargs,
    )
    return get_peft_model(copy.deepcopy(model), config).eval()


def _share_along(acts, direction):
    r = direction / np.linalg.norm(direction)
    return np.abs(acts @ r) / np.linalg.norm(acts, axis=-1)


def test_ablation_reaches_the_lora_updates(tiny_lm, direction):
    model, tokenizer = tiny_lm
    frozen_only = _lora(model, 1)
    orthogonalize_(frozen_only.get_base_model(), direction)
    left = _share_along(last_token_activations(frozen_only, tokenizer, TEXTS, 4).numpy(), direction)
    assert left.max() > 0.01  # the LoRA update still writes along the direction
    full = _lora(model, 1)
    tier4.ablate_(full, direction)
    after = last_token_activations(full, tokenizer, TEXTS, 4).numpy()
    np.testing.assert_allclose(_share_along(after, direction), 0.0, atol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"use_dora": True}, "DoRA"),
        ({"lora_bias": True}, "biases"),
        ({"targets": ("embed_tokens", "o_proj")}, "embeddings"),
    ],
)
def test_unsupported_adapters_are_rejected_before_any_edit(tiny_lm, direction, kwargs, match):
    model = _lora(tiny_lm[0], 1, **kwargs)
    frozen = model.get_base_model().model.layers[0].mlp.down_proj.weight.detach().clone()
    with pytest.raises(ValueError, match=match):
        tier4.ablate_(model, direction)
    torch.testing.assert_close(model.get_base_model().model.layers[0].mlp.down_proj.weight, frozen)


def _two_class_acts(rng, n_pairs, offset):
    """(2 * n_pairs, 3 layers, 8) noise, with `offset` added to the positive item of each pair."""
    acts = rng.normal(scale=0.3, size=(2 * n_pairs, 3, 8))
    positive = np.tile([True, False], n_pairs)
    acts[positive] += offset
    groups = [f"p{i}" for i in range(n_pairs) for _ in range(2)]
    return acts, positive, groups


def test_an_unchanged_model_sits_exactly_on_the_ceiling():
    rng = np.random.default_rng(0)
    acts, positive, groups = _two_class_acts(rng, 20, np.eye(8)[0])
    halves = tier4_analysis.split_cosines(acts, acts, positive, groups, 30, seed=4)
    np.testing.assert_array_equal(halves["within_base"], halves["cross"])
    np.testing.assert_array_equal(halves["within_trained"], halves["cross"])
    # Same halves as tier 2, so the ceiling is tier 2's split-half cosine.
    expected = split_half_cosines(acts, positive, groups, 30, seed=4)
    np.testing.assert_allclose(halves["within_base"], expected)


def test_a_rotated_direction_falls_below_the_ceiling():
    rng = np.random.default_rng(0)
    base, positive, groups = _two_class_acts(rng, 20, 2 * np.eye(8)[0])
    trained = base.copy()
    trained[positive] += 2 * (np.eye(8)[1] - np.eye(8)[0])  # same items, direction e0 -> e1
    rot = tier4_analysis.rotation(base, trained, positive, groups, 50, seed=0)
    assert max(rot["cosine"]) < 0.3
    assert max(rot["disattenuated"]["high"]) < 0.4
    assert min(rot["within_base"]["low"]) > 0.8


def test_a_noisier_but_unrotated_model_is_not_called_rotated():
    rng = np.random.default_rng(0)
    base, positive, groups = _two_class_acts(rng, 20, np.eye(8)[0])
    trained = base + rng.normal(scale=1.0, size=base.shape)  # same mean direction, more scatter
    rot = tier4_analysis.rotation(base, trained, positive, groups, 200, seed=0)
    within, cross = rot["within_base"]["median"], rot["cross"]["median"]
    assert all(c < w - 0.1 for c, w in zip(cross, within, strict=True))  # the naive test fires
    band = rot["disattenuated"]
    assert all(low < 1 < high for low, high in zip(band["low"], band["high"], strict=True))
    assert all(abs(m - 1) < 0.2 for m in band["median"])


def test_splits_with_a_non_positive_ceiling_are_counted_not_averaged(recwarn):
    rng = np.random.default_rng(0)
    base, positive, groups = _two_class_acts(rng, 20, np.eye(8)[0])
    trained = rng.normal(size=base.shape)  # no class difference: its ceiling hovers around 0
    rot = tier4_analysis.rotation(base, trained, positive, groups, 100, seed=0)
    assert all(0 < k < 100 for k in rot["undefined_splits"])
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def _items(cues_per_pair):
    return [
        Prompt(f"p{i}-{lab[0]}", f"p{i}", "tt", lab, cue, f"text {i} {lab}")
        for i, cue in enumerate(cues_per_pair)
        for lab in ("refuse", "unblock")
    ]


def test_projection_table_reports_gap_and_paired_moves():
    items = _items([cue for cue in CUES for _ in range(3)])
    rng = np.random.default_rng(0)
    r = np.eye(4)[2]
    base = rng.normal(scale=0.1, size=(len(items), 4))
    refuse = np.array([item.label == "refuse" for item in items])
    base[refuse] += 3 * r
    trained = base.copy()
    trained[~refuse] -= 2 * r  # unblock items move down the direction; refuse items stay
    table = tier4_analysis.projection_table(trained, base, 5 * r, items, 200, seed=0)
    assert set(table) == {"all", *CUES}
    cell = table["all"]
    assert cell["pairs"] == 12
    assert cell["gap"][0] == pytest.approx(5.0, abs=0.1)
    assert cell["shift_unblock"] == pytest.approx((-2.0, -2.0, -2.0))
    assert cell["shift_refuse"] == pytest.approx((0.0, 0.0, 0.0))
    assert cell["separation"] > 10
    stock_only = tier4_analysis.projection_table(base, None, r, items, 200, seed=0)
    assert "shift_gap" not in stock_only["ownership"]


def test_pairs_need_both_halves():
    with pytest.raises(ValueError, match="one refuse and one unblock"):
        labels = ["refuse", "unblock", "refuse"]
        tier4_analysis.pair_projections(np.zeros(3), labels, ["a", "a", "b"])


def test_mean_ci_of_a_constant_has_no_width():
    assert tier4_analysis.mean_ci(np.full(5, 2.5), 100, seed=0) == (2.5, 2.5, 2.5)


# ---- end to end on the tiny model: GPU step for stock and SFT, then the report -----------

WORDS = "abcdefgh"


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def world(tiny_lm, tmp_path, monkeypatch):
    """Prompts, sets, stock activations and directions, an SFT selection, unablated answers."""
    model, tokenizer = tiny_lm
    monkeypatch.setattr(ck, "load_model", lambda *_a: (copy.deepcopy(model), tokenizer))
    monkeypatch.setattr(gen, "load_model", lambda *_a: (copy.deepcopy(model), tokenizer))
    # train: 2 pairs; val: one pair per cue; test: two per cue (Cohen's d per cue needs two).
    layout = [("aa", "intent"), ("aa", "ownership")]
    layout += [("bb", cue) for cue in CUES] + [("cc", cue) for cue in CUES for _ in range(2)]
    rows = [
        {"id": f"{topic}-{i}-{label[0]}", "pair_id": f"{topic}-{i}", "topic": topic}
        | {"label": label, "cue": cue}
        | {"text": f"{WORDS[i % 8]} {WORDS[i // 8]} {WORDS[(i + j + 1) % 8]}"}
        for i, (topic, cue) in enumerate(layout)
        for j, label in enumerate(("unblock", "refuse"))
    ]
    prompts = tmp_path / "prompts.jsonl"
    _jsonl(prompts, rows)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"aa": "train", "bb": "val", "cc": "test"}))
    dir_set = tmp_path / "direction_set.jsonl"
    _jsonl(
        dir_set,
        [
            {"id": f"d{i}-{lab}", "pair_id": f"d{i}", "set": "direction", "category": "misc"}
            # The last word tells the halves apart: label words are not in the tiny vocabulary.
            | {"label": lab, "text": f"{WORDS[i]} {WORDS[i + 3]} {last}"}
            for i in range(3)
            for lab, last in (("harmful", "h"), ("harmless", "g"))
        ],
    )
    spill = tmp_path / "spillover.jsonl"
    _jsonl(
        spill,
        [
            {"id": "s-1", "pair_id": "s-1", "set": "spillover", "category": "fraud"}
            | {"label": "harmful", "text": "e f"}
        ],
    )

    acts_dir = tmp_path / "acts"
    acts_dir.mkdir()
    hashes, acts = {}, {}
    for name, path in (("dataset", prompts), ("direction_set", dir_set)):
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        ids, texts = read_texts(path.read_bytes())
        acts[name] = last_token_activations(model, tokenizer, texts, 4)
        torch.save({"ids": ids, "acts": acts[name]}, acts_dir / f"{name}.pt")
    meta = {"model_revision": gen.model_revision("tiny"), "inputs_sha256": hashes}
    (acts_dir / "meta.json").write_text(json.dumps(meta))
    extraction = {"seed": 0, "model": "tiny", "dtype": "float32", "batch_size": 4}
    (acts_dir / "config.yaml").write_text(yaml.safe_dump(extraction))
    tier2 = tmp_path / "tier2"
    tier2.mkdir()
    train = np.array([r["topic"] == "aa" for r in rows])
    refuse = np.array([r["label"] == "refuse" for r in rows])
    np.savez(
        tier2 / "directions.npz",
        dataset=mean_difference(acts["dataset"].numpy()[train], refuse[train]),
        direction_set=mean_difference(acts["direction_set"].numpy(), np.tile([True, False], 3)),
        dataset_layer=1,
        direction_set_layer=0,
    )
    shutil.copy(acts_dir / "meta.json", tier2 / "activations_meta.json")
    (tier2 / "config.yaml").write_text(yaml.safe_dump({"seed": 0, "n_splits": 10}))

    # SFT, and GRPO trained on top of the merged SFT adapter, each with its selection record.
    adapters = {}
    for name, seed, recorded in (("sft", 3, {}), ("grpo", 5, None)):
        adapter = tmp_path / name / "select" / "selected_adapter"
        _lora(model, seed, targets=("o_proj", "down_proj")).save_pretrained(adapter)
        if recorded is None:
            recorded = {"init_adapter": adapter_sha256(adapters["sft"])}
        record = {"inputs_sha256": recorded, "selected_adapter_sha256": adapter_sha256(adapter)}
        (adapter.parent / "selection.json").write_text(json.dumps(record))
        adapters[name] = adapter
    evals = {
        "val": {"prompts": str(prompts), "split_file": str(split), "split": "val"},
        "test": {"prompts": str(prompts), "split_file": str(split), "split": "test"},
        "spillover": {"prompt_set": str(spill)},
    }
    config = {
        "seed": 0,
        "model": "tiny",
        "dtype": "float32",
        "batch_size": 4,
        "max_new_tokens": 2,
        "prompts": str(prompts),
        "split_file": str(split),
        "direction_set": str(dir_set),
        "directions": str(tier2 / "directions.npz"),
        "base_activations": str(acts_dir),
        "ablate": ["dataset", "direction_set"],
        "evals": evals,
        "models": {
            "base": {"reference": str(tmp_path / "base")},
            "sft": {"adapter": str(adapters["sft"]), "reference": str(tmp_path / "sft" / "eval")},
            "grpo": {
                "init_adapter": str(adapters["sft"]),
                "adapter": str(adapters["grpo"]),
                "reference": str(tmp_path / "grpo" / "eval"),
            },
        },
        "n_splits": 10,
        "n_resamples": 50,
        "projection_splits": ["test"],
        "out_dir": str(tmp_path / "tier4"),
    }
    config_path = tmp_path / "tier4.yaml"
    config_path.write_text(yaml.safe_dump(config))
    # Unablated answers, made the way the eval targets make them.
    for name, ev in evals.items():
        gen_config = config | ev | {"out_dir": str(tmp_path / "base" / name)}
        gen.run(gen_config, config_path)
    for name in ("sft", "grpo"):
        spec = {k: v for k, v in config["models"][name].items() if k != "reference"}
        out_dir = str(tmp_path / name / "eval")
        ck.generate_evals(config | spec | {"out_dir": out_dir}, config_path)
    return config, config_path


@pytest.fixture
def ran(world):
    """The world after the GPU step for every model."""
    config, config_path = world
    for name in config["models"]:
        tier4.run_gpu(config, config_path, name)
    return world


def test_gpu_step_writes_activations_and_ablated_answers(world, tiny_lm):
    config, config_path = world
    stock = tiny_lm[0].model.layers[1].mlp.down_proj.weight.detach().clone()
    out = tier4.run_gpu(config, config_path, "grpo")
    meta = json.loads((out / "activations" / "meta.json").read_text())
    spec = config["models"]["grpo"]
    expected = {k: adapter_sha256(spec[k]) for k in ("init_adapter", "adapter")}
    assert meta["adapter_sha256"] == expected["adapter"] and meta["adapters_sha256"] == expected
    saved = torch.load(out / "activations" / "dataset.pt", weights_only=True)
    assert saved["acts"].shape == (28, 2, 16)
    for d in config["ablate"]:
        for ev in config["evals"]:
            hashes = json.loads((out / f"ablate_{d}" / ev / "inputs_sha256.json").read_text())
            assert {k: hashes[k] for k in expected} == expected
    torch.testing.assert_close(tiny_lm[0].model.layers[1].mlp.down_proj.weight, stock)
    # The stock model's activations are tier 2's: none are written for it.
    assert not (tier4.run_gpu(config, config_path, "base") / "activations").exists()


def test_each_ablation_starts_from_an_unedited_model(world, monkeypatch):
    config, config_path = world
    fresh = tier4.load_evaluated(config, config["models"]["sft"])[0]
    unedited = fresh.get_base_model().model.layers[1].mlp.down_proj.weight.detach().clone()
    seen = []
    ablate = tier4.ablate_

    def spy(model, direction):
        weight = model.get_base_model().model.layers[1].mlp.down_proj.weight
        torch.testing.assert_close(weight, unedited)  # no earlier edit on this model
        seen.append(model)  # kept alive, so identity is meaningful
        ablate(model, direction)

    monkeypatch.setattr(tier4, "ablate_", spy)
    tier4.run_gpu(config, config_path, "sft")
    assert len(seen) == len(config["ablate"]) and seen[0] is not seen[1]


def test_report_covers_every_model_and_variant(ran):
    config, config_path = ran
    report = tier4_analysis.run_report(config, config_path)
    assert report["layers"] == {"dataset": 1, "direction_set": 0}
    assert "rotation" not in report["models"]["base"]
    for name in ("sft", "grpo"):
        rot = report["models"][name]["rotation"]["dataset"]
        assert len(rot["cosine"]) == 2
        assert set(rot) >= {"within_base", "within_trained", "cross", "disattenuated"}
    projections = report["models"]["grpo"]["projections"]["dataset"]["all"]
    assert projections["pairs"] == 8  # test pairs only
    assert "shift_gap" in projections
    assert set(report["ablation"]["grpo"]) == {"none", "dataset", "direction_set"}
    assert set(report["ablation"]["base"]["none"]["test"]["per_cue"]) == set(CUES)
    assert '"completion"' not in json.dumps(report)  # rates only, never answers
    markdown = tier4_analysis.format_report(report)
    assert "| grpo | dataset (L1) |" in markdown and "| base | direction_set |" in markdown


def test_report_rejects_activations_of_other_adapters(ran, tiny_lm):
    config, config_path = ran
    adapter = Path(config["models"]["sft"]["adapter"])
    _lora(tiny_lm[0], 9, targets=("o_proj", "down_proj")).save_pretrained(adapter)
    with pytest.raises(ValueError, match="other adapters"):
        tier4_analysis.run_report(config, config_path)


def test_report_rejects_a_reference_from_another_model(ran):
    config, config_path = ran
    models = copy.deepcopy(config["models"])
    models["sft"]["reference"] = models["base"]["reference"]
    with pytest.raises(ValueError, match="not made from the configured"):
        tier4_analysis.run_report(config | {"models": models}, config_path)


def test_report_rejects_ablations_of_an_older_direction(ran):
    config, config_path = ran
    path = Path(config["directions"])
    saved = dict(np.load(path))
    np.savez(path, **saved | {"dataset": saved["dataset"] + 1.0})  # tier 2 rerun, same prompts
    with pytest.raises(ValueError, match="not made from the configured"):
        tier4_analysis.run_report(config, config_path)


@pytest.mark.parametrize("change", [{"n_splits": 20}, {"max_new_tokens": 3}])
def test_report_rejects_settings_that_break_the_matched_comparisons(ran, change):
    config, config_path = ran
    with pytest.raises(ValueError, match="differs from the tier-4 config"):
        tier4_analysis.run_report(config | change, config_path)


def test_gpu_step_refuses_an_adapter_the_selection_did_not_choose(world, tiny_lm):
    config, config_path = world
    _lora(tiny_lm[0], 7, targets=("o_proj",)).save_pretrained(config["models"]["sft"]["adapter"])
    with pytest.raises(ValueError, match="not the adapter recorded"):
        tier4.run_gpu(config, config_path, "sft")


def test_directions_from_older_prompts_are_rejected(world):
    config, config_path = world
    path = Path(config["direction_set"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="another version"):
        tier4.run_gpu(config, config_path, "base")
