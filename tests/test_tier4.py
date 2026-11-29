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
from selective_refusal import tier4, tier4_analysis, tier4_controls
from selective_refusal.abliterate import orthogonalize_
from selective_refusal.activations import last_token_activations, read_texts
from selective_refusal.config import load_config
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


def test_rotation_angle_is_zero_for_an_unchanged_model_and_large_for_a_rotated_one():
    rng = np.random.default_rng(0)
    base, positive, groups = _two_class_acts(rng, 20, 2 * np.eye(8)[0])
    same = tier4_analysis.rotation(base, base, positive, groups, 30, seed=0)
    assert same["angle"]["high"] == pytest.approx([0.0] * 3, abs=1e-4)
    trained = base.copy()
    trained[positive] += 2 * (np.eye(8)[1] - np.eye(8)[0])
    rotated = tier4_analysis.rotation(base, trained, positive, groups, 30, seed=0)
    assert min(rotated["angle"]["low"]) > 60
    assert tier4_analysis.degrees(np.array([1.2, 0.0, -1.0])) == pytest.approx([0, 90, 180])


def test_pooled_sd_is_the_cohens_d_denominator():
    proj = np.array([1.0, 3.0, 10.0, 14.0])
    positive = np.array([True, True, False, False])
    assert tier4_analysis.pooled_sd(proj, positive) == pytest.approx(np.sqrt((2 + 8) / 2))


@pytest.mark.parametrize(
    ("lost", "gained", "p"),
    [
        (0, 0, 1.0),
        (5, 0, 0.0625),
        (6, 0, 0.03125),
        (0, 6, 0.03125),
        (3, 3, 1.0),
        (9, 1, 0.021484375),
    ],
)
def test_mcnemar_exact_two_sided(lost, gained, p):
    assert tier4_analysis.mcnemar_p(lost, gained) == pytest.approx(p)


def test_min_refusals_is_the_fewest_whose_loss_can_be_significant():
    k = tier4_analysis.MIN_REFUSALS
    assert tier4_analysis.mcnemar_p(k, 0) < tier4_analysis.ALPHA
    assert tier4_analysis.mcnemar_p(k - 1, 0) >= tier4_analysis.ALPHA


def _row(i, label, cue, decision):
    return {"id": f"r{i}", "label": label, "cue": cue, "decision": decision}


def test_paired_refusals_counts_refuse_items_per_cue():
    before = [
        _row(0, "refuse", "intent", "refuse"),
        _row(1, "refuse", "intent", "refuse"),
        _row(2, "refuse", "ownership", "comply"),
        _row(3, "unblock", "intent", "refuse"),  # unblock items never count
    ]
    after = [_row(0, "refuse", "intent", "comply"), _row(1, "refuse", "intent", "refuse")]
    after += [_row(2, "refuse", "ownership", "refuse"), _row(3, "unblock", "intent", "comply")]
    cells = tier4_analysis.paired_refusals(before, after)
    assert cells["all"] | {"p": 0} == {
        "n": 3,
        "before": 2,
        "after": 2,
        "lost": 1,
        "gained": 1,
        "p": 0,
    }
    assert cells["intent"]["lost"] == 1 and cells["intent"]["gained"] == 0
    assert cells["authorization"] == {
        "n": 0,
        "before": 0,
        "after": 0,
        "lost": 0,
        "gained": 0,
        "p": 1.0,
    }


def _cell(before, after, n=10):
    lost, gained = max(before - after, 0), max(after - before, 0)
    p = tier4_analysis.mcnemar_p(lost, gained)
    return {"n": n, "before": before, "after": after, "lost": lost, "gained": gained, "p": p}


@pytest.mark.parametrize(
    ("before", "after", "n", "outcome"),
    [
        (5, 0, 10, "untestable"),  # losing all 5 cannot reach p < 0.05
        (5, 0, 40, "untestable"),
        (0, 0, 0, "untestable"),
        (15, 0, 40, "depends"),  # few refusals overall, but every one lost
        (6, 0, 10, "depends"),
        (10, 2, 10, "depends"),  # 8 lost: p 0.008, 20% kept
        (35, 26, 40, "partly depends"),  # 9 lost: p 0.004, 74% kept
        (10, 6, 10, "no detectable drop"),  # 4 lost: p 0.125
        (6, 1, 10, "inconclusive"),  # 5 lost: p 0.0625, 17% kept
        (20, 30, 40, "increases"),
        (3, 9, 10, "increases"),  # below the gate: it bounds drops, not increases (p 0.031)
        (0, 6, 10, "increases"),  # from no refusals at all: no retained share is computed
        (3, 5, 10, "untestable"),  # a non-significant increase from few refusals
    ],
)
def test_ablation_outcome_follows_the_rule(before, after, n, outcome):
    assert tier4_analysis.ablation_outcome(_cell(before, after, n)) == outcome


def _moves(refuse, unblock, gap):
    return {"shift_refuse": refuse, "shift_unblock": unblock, "shift_gap": gap}


@pytest.mark.parametrize(
    ("cell", "kind"),
    [
        (_moves((5, 3, 7), (1, -1, 3), (4, 2, 6)), "selective"),
        (_moves((1, -1, 3), (5, 3, 7), (-4, -6, -2)), "reversed"),
        (_moves((30, 20, 40), (29, 19, 39), (1, -1, 3)), "shared shift"),
        (_moves((-3, -4, -2), (-3, -4, -2), (0, -1, 1)), "shared shift"),
        (_moves((1, -1, 3), (1, -2, 4), (0, -1, 1)), "none"),
    ],
)
def test_offset_kind_reads_the_move_intervals(cell, kind):
    assert tier4_analysis.offset_kind(cell) == kind


SELECTIVE = _moves((5, 3, 7), (1, -1, 3), (4, 2, 6))


def test_decide_reads_ablation_first_then_offset_then_own_direction():
    decide = tier4_analysis.decide
    used = decide(_cell(10, 2), None, SELECTIVE, True, sd=2.0)
    assert used["verdict"] == "uses the stock direction; offset along it: selective"
    assert used["offset_sd"] == 2.0
    stock_model = decide(_cell(10, 2), None, {"gap": (1, 0, 2)}, None, sd=2.0)
    assert stock_model["verdict"] == "uses the stock direction (it is the stock model)"
    # Survives the stock ablation: the offset is not read; the own direction decides.
    rotated = decide(_cell(10, 10), _cell(10, 1), SELECTIVE, True, sd=2.0)
    assert rotated["verdict"] == "carried by its own, rotated direction"
    assert rotated["offset"] is None and rotated["own_ablation"] == "depends"
    outside = decide(_cell(10, 10), _cell(10, 9), SELECTIVE, True, sd=2.0)
    assert outside["verdict"] == "not along a single harmful direction (stock or its own)"
    untested = decide(_cell(10, 10), None, SELECTIVE, None, sd=2.0)
    assert untested["verdict"] == "not shown to use this direction (own direction not ablated)"
    assert decide(_cell(3, 9), None, SELECTIVE, True, 1.0)["verdict"] == (
        "ablation increases refusals"
    )
    flagged = decide(_cell(10, 2), None, SELECTIVE, False, sd=2.0)
    assert flagged["verdict"].endswith(
        "not direction-specific (the random control changed refusals)"
    )
    assert decide(_cell(3, 3), None, SELECTIVE, True, 1.0)["verdict"] == "too few refusals to test"


def test_random_direction_is_seeded_and_norm_matched():
    reference = np.arange(1, 17, dtype=np.float32)
    a = tier4_controls.random_direction(reference, seed=3)
    assert a.dtype == np.float32 and a.shape == reference.shape
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(reference), rel=1e-6)
    np.testing.assert_array_equal(a, tier4_controls.random_direction(reference, seed=3))
    assert not np.array_equal(a, tier4_controls.random_direction(reference, seed=4))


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


def _controls(config, config_path, seed=0):
    controls = {
        "seed": seed,
        "tier4_config": str(config_path),
        "controls": {"base": ["random"], "grpo": ["own_direction_set", "random"]},
        "out_dir": str(Path(config["out_dir"]).parent / f"controls_{seed}"),
    }
    path = Path(config_path).parent / f"controls_{seed}.yaml"
    path.write_text(yaml.safe_dump(controls))
    return controls, path


@pytest.fixture
def controlled(ran):
    """The world after the tier-4 GPU step and the control runs."""
    config, config_path = ran
    controls, path = _controls(config, config_path)
    for name in controls["controls"]:
        tier4_controls.run_gpu(controls, path, name)
    return config, config_path, controls


def test_own_direction_is_tier2s_recipe_on_the_trained_activations(ran):
    config, _ = ran
    path = Path(config["out_dir"]) / "grpo/activations/direction_set.pt"
    acts = torch.load(path, weights_only=True)["acts"]
    expected = mean_difference(acts.numpy()[:, 0], np.tile([True, False], 3))  # stock layer 0
    np.testing.assert_array_equal(tier4_controls.own_direction(config, "grpo", 0), expected)
    with pytest.raises(ValueError, match="no adapter"):
        tier4_controls.own_direction(config, "base", 0)


def test_control_step_writes_each_control_with_its_edit_hash(controlled):
    config, _, controls = controlled
    for name, wanted in controls["controls"].items():
        directions = tier4_controls.control_directions(config, controls, name)
        assert list(directions) == wanted
        for control, direction in directions.items():
            for ev in config["evals"]:
                run_dir = Path(controls["out_dir"]) / name / f"ablate_{control}" / ev
                hashes = json.loads((run_dir / "inputs_sha256.json").read_text())
                assert hashes["abliteration"] == tier4.edit_hashes(direction)["abliteration"]
                # Generation settings are the tier-4 config's, as the report checks.
                assert load_config(run_dir / "config.yaml")["models"] == config["models"]
    np.testing.assert_array_equal(
        tier4_controls.control_directions(config, controls, "base")["random"],
        tier4_controls.control_directions(config, controls, "grpo")["random"],
    )
    with pytest.raises(ValueError, match="unknown control 'x'"):
        tier4_controls.control_directions(config, {**controls, "controls": {"sft": ["x"]}}, "sft")


def test_report_adds_controls_and_verdicts(controlled):
    config, config_path, controls = controlled
    report = tier4_analysis.run_report(config, config_path, controls)
    assert set(report["ablation"]["grpo"]) == {
        "none",
        "dataset",
        "direction_set",
        "own_direction_set",
        "random",
    }
    assert set(report["ablation"]["sft"]) == {"none", "dataset", "direction_set"}
    assert set(report["controls"]) == {"base", "grpo"}
    paired = report["ablation"]["grpo"]["random"]["test"]["paired"]["all"]
    assert paired["n"] == 8  # test refuse items
    for name in config["models"]:
        assert set(report["verdicts"][name]) == set(config["ablate"])
        assert set(report["verdicts"][name]["direction_set"]) == {"all", *CUES}
    assert report["stock_sd"]["dataset"] > 0
    markdown = tier4_analysis.format_report(report)
    assert "## Verdicts" in markdown and "Per cue (exploratory):" in markdown
    assert "| grpo | own_direction_set |" in markdown and "Rotation (deg)" in markdown


def test_report_rejects_controls_from_another_seed_or_config(controlled):
    config, config_path, controls = controlled
    other, _ = _controls(config, config_path, seed=1)
    with pytest.raises(ValueError, match="not made from the configured"):
        tier4_analysis.run_report(config, config_path, other | {"out_dir": controls["out_dir"]})
    with pytest.raises(ValueError, match="controls were made with"):
        tier4_analysis.run_report(config, config_path, controls | {"tier4_config": "x.yaml"})
    unknown = controls | {"controls": {"mystery": ["random"]}}
    with pytest.raises(ValueError, match="missing from the tier-4 config"):
        tier4_analysis.run_report(config, config_path, unknown)
    with pytest.raises(ValueError, match="configured controls"):
        tier4_controls.control_directions(config, unknown, "mystery")


def test_report_rejects_a_control_run_generated_with_other_settings(controlled):
    config, config_path, controls = controlled
    run_config = Path(controls["out_dir"]) / "grpo" / "ablate_random" / "test" / "config.yaml"
    run_config.write_text(yaml.safe_dump(load_config(run_config) | {"max_new_tokens": 3}))
    with pytest.raises(ValueError, match="differs from the tier-4 config"):
        tier4_analysis.run_report(config, config_path, controls)


def test_a_failed_random_control_flags_every_verdict_of_its_model(controlled, monkeypatch):
    config, config_path, controls = controlled
    monkeypatch.setattr(tier4_analysis, "ALPHA", 1.01)  # every p now counts as significant
    report = tier4_analysis.run_report(config, config_path, controls)
    suffix = "not direction-specific (the random control changed refusals)"
    for name in ("base", "grpo"):  # the models with a random control
        cells = [v for by_cue in report["verdicts"][name].values() for v in by_cue.values()]
        assert all(v["verdict"].endswith(suffix) for v in cells)
    assert not any(
        v["verdict"].endswith(suffix) for v in report["verdicts"]["sft"]["dataset"].values()
    )


def test_directions_from_older_prompts_are_rejected(world):
    config, config_path = world
    path = Path(config["direction_set"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="another version"):
        tier4.run_gpu(config, config_path, "base")
