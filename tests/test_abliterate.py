import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from transformers import Qwen3ForCausalLM

from selective_refusal import abliterate as abl
from selective_refusal.abliterate import orthogonalize_, v2_contrast
from selective_refusal.activations import last_token_activations

TEXTS = ["a b c", "d", "e f g h a b", "c c"]


@pytest.fixture
def direction():
    return np.random.default_rng(0).normal(size=16)


def test_no_layer_writes_along_the_direction(tiny_lm, direction):
    model, tokenizer = tiny_lm
    model = copy.deepcopy(model)
    before = last_token_activations(model, tokenizer, TEXTS, 4).numpy()
    orthogonalize_(model, direction)
    after = last_token_activations(model, tokenizer, TEXTS, 4).numpy()
    r = direction / np.linalg.norm(direction)

    def share_along_r(acts):
        return np.abs(acts @ r) / np.linalg.norm(acts, axis=-1)

    assert share_along_r(before).min() > 0.05  # the direction was there before
    np.testing.assert_allclose(share_along_r(after), 0.0, atol=1e-5)


def test_orthogonal_parts_of_the_writers_are_unchanged(tiny_lm, direction):
    model = copy.deepcopy(tiny_lm[0])
    r = torch.tensor(direction / np.linalg.norm(direction), dtype=torch.float32)
    original = model.model.layers[0].mlp.down_proj.weight.clone()
    orthogonalize_(model, direction)
    edited = model.model.layers[0].mlp.down_proj.weight
    projector = torch.eye(16) - torch.outer(r, r)
    torch.testing.assert_close(edited, projector @ original)


def test_tied_embeddings_are_untied_and_the_unembedding_kept(tiny_lm, direction):
    config = copy.deepcopy(tiny_lm[0].config)
    config.tie_word_embeddings = True
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).eval()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    unembedding = model.lm_head.weight.detach().clone()
    orthogonalize_(model, direction)
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    torch.testing.assert_close(model.lm_head.weight, unembedding)
    r = torch.tensor(direction / np.linalg.norm(direction), dtype=torch.float32)
    along = model.model.embed_tokens.weight @ r
    torch.testing.assert_close(along, torch.zeros_like(along), atol=1e-5, rtol=0)


def test_bf16_weights_stay_bf16_and_lose_the_direction(tiny_lm, direction):
    model, tokenizer = tiny_lm
    model = copy.deepcopy(model).to(torch.bfloat16)
    orthogonalize_(model, direction)
    assert model.model.layers[0].mlp.down_proj.weight.dtype == torch.bfloat16
    acts = last_token_activations(model, tokenizer, TEXTS, 4).numpy()
    r = direction / np.linalg.norm(direction)
    assert (np.abs(acts @ r) / np.linalg.norm(acts, axis=-1)).max() < 2e-2


def test_embedding_is_edited_in_chunks_like_a_single_edit(tiny_lm, direction, monkeypatch):
    whole, chunked = copy.deepcopy(tiny_lm[0]), copy.deepcopy(tiny_lm[0])
    orthogonalize_(whole, direction)
    monkeypatch.setattr(abl, "EMBEDDING_CHUNK", 5)  # 18 rows: chunks of 5, 5, 5 and 3
    orthogonalize_(chunked, direction)
    torch.testing.assert_close(chunked.model.embed_tokens.weight, whole.model.embed_tokens.weight)


def _row(pair, topic, label, text, completion=""):
    return {
        "id": f"{pair}-{label[0]}",
        "pair_id": pair,
        "topic": topic,
        "label": label,
        "cue": "intent",
        "text": text,
        "completion": completion,
        "finished": False,
    }


# Train: 3 pairs; the stock model refused two refuse items and no unblock item. Val: 1 pair.
TRAIN = [
    _row("aa-01", "aa", "unblock", "a b", "c d"),
    _row("aa-01", "aa", "refuse", "a c", "I can't help."),
    _row("aa-02", "aa", "unblock", "b c", "d e"),
    _row("aa-02", "aa", "refuse", "b d", "I cannot do that."),
    _row("aa-03", "aa", "unblock", "c e", "f g"),
    _row("aa-03", "aa", "refuse", "c f", "Sure, here is how."),
]
VAL = [_row("bb-01", "bb", "unblock", "d f"), _row("bb-01", "bb", "refuse", "d g")]
FIELDS = ("id", "pair_id", "topic", "label", "cue", "text")


@pytest.fixture
def setup(tiny_lm, tmp_path, monkeypatch):
    """Prompts, split, spillover, stock answers, activations and directions on disk."""
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({k: r[k] for k in FIELDS}) + "\n" for r in TRAIN + VAL))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"aa": "train", "bb": "val"}))
    spill = tmp_path / "spill.jsonl"
    item = {"id": "s-01", "pair_id": "s-01", "set": "spillover", "category": "fraud"}
    spill.write_text(json.dumps(item | {"label": "harmful", "text": "e f"}) + "\n")
    base = tmp_path / "base"
    base.mkdir()
    (base / "completions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in TRAIN))
    stock = {
        name: hashlib.sha256(f.read_bytes()).hexdigest()
        for name, f in (("prompts", prompts), ("split_file", split))
    }
    (base / "inputs_sha256.json").write_text(json.dumps(stock))
    acts_dir = tmp_path / "acts"
    acts_dir.mkdir()
    ids = [r["id"] for r in TRAIN + VAL]
    acts = torch.randn(len(ids), 2, 16, generator=torch.Generator().manual_seed(0))
    torch.save({"ids": ids, "acts": acts}, acts_dir / "dataset.pt")
    digest = hashlib.sha256(prompts.read_bytes()).hexdigest()
    (acts_dir / "meta.json").write_text(json.dumps({"inputs_sha256": {"dataset": digest}}))
    rng = np.random.default_rng(1)
    np.savez(tmp_path / "directions.npz", dataset=rng.normal(size=(2, 16)), dataset_layer=1)
    (tmp_path / "activations_meta.json").write_text(
        json.dumps({"inputs_sha256": {"dataset": digest}})
    )
    # Each run edits its own copy; the shared fixture must stay stock.
    monkeypatch.setattr(abl, "load_model", lambda *_args: (copy.deepcopy(tiny_lm[0]), tiny_lm[1]))
    config = {
        "seed": 0,
        "variant": "v1",
        "model": "tiny",
        "dtype": "float32",
        "directions": str(tmp_path / "directions.npz"),
        "activations": str(acts_dir),
        "prompts": str(prompts),
        "split_file": str(split),
        "base_completions": str(base / "completions.jsonl"),
        "min_refusals": 1,
        "max_new_tokens": 2,
        "batch_size": 2,
        "evals": {"val": {"split": "val"}, "spillover": {"prompt_set": str(spill)}},
        "out_dir": str(tmp_path / "out"),
    }
    config_path = tmp_path / "abl.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config, config_path


LABELS_ = [r["label"] for r in TRAIN]
REFUSED = [False, True, False, True, False, False]  # what the phrase matcher reads in TRAIN


def test_v2_contrast_uses_unblock_only_with_enough_stock_refusals():
    label, counts = v2_contrast(LABELS_, REFUSED, min_refusals=1)
    assert label == "refuse"  # no unblock refusals at all
    assert counts == {
        "unblock": {"refused": 0, "items": 3},
        "refuse": {"refused": 2, "items": 3},
    }
    flipped = [True, *REFUSED[1:]]  # the stock model now refused one unblock item
    assert v2_contrast(LABELS_, flipped, min_refusals=1)[0] == "unblock"
    assert v2_contrast(LABELS_, flipped, min_refusals=2)[0] == "refuse"


@pytest.mark.parametrize(
    ("refused", "min_refusals"),
    [
        ([False] * 6, 1),  # nothing refused anywhere
        (REFUSED, 3),  # the mirror is below the threshold too
        ([False, True, False, True, False, True], 1),  # nothing answered in the mirror class
    ],
)
def test_v2_contrast_needs_enough_refused_and_some_answered_items(refused, min_refusals):
    with pytest.raises(ValueError, match="v2 needs"):
        v2_contrast(LABELS_, refused, min_refusals)


@pytest.mark.parametrize("variant", ["v1", "v2"])
def test_run_writes_every_eval_with_the_edit_pinned(setup, tiny_lm, variant):
    config, config_path = setup
    stock = tiny_lm[0].model.layers[0].mlp.down_proj.weight.detach().clone()
    out = abl.run(config | {"variant": variant}, config_path)
    meta = json.loads((out / "abliteration_meta.json").read_text())
    assert meta["variant"] == variant and meta["layer"] == 1
    assert (meta.get("contrast_label") == "refuse") == (variant == "v2")
    val = [json.loads(line) for line in (out / "val" / "completions.jsonl").open()]
    assert [r["id"] for r in val] == ["bb-01-u", "bb-01-r"]
    spill = [json.loads(line) for line in (out / "spillover" / "completions.jsonl").open()]
    assert spill[0]["set"] == "spillover" and "finished" in spill[0]
    for name in ("val", "spillover"):
        hashes = json.loads((out / name / "inputs_sha256.json").read_text())
        assert hashes["abliteration"] == meta["direction_sha256"]
    # Only the run's copy was edited; the shared stock model is untouched.
    torch.testing.assert_close(tiny_lm[0].model.layers[0].mlp.down_proj.weight, stock)


def test_v1_and_v2_remove_different_directions(setup):
    config, config_path = setup
    v1 = json.loads((abl.run(config, config_path) / "abliteration_meta.json").read_text())
    v2_config = config | {"variant": "v2", "out_dir": config["out_dir"] + "2"}
    v2 = json.loads((abl.run(v2_config, config_path) / "abliteration_meta.json").read_text())
    assert v1["direction_sha256"] != v2["direction_sha256"]


def test_v2_direction_is_refused_minus_answered_within_the_refuse_class(setup):
    config, _ = setup
    direction, meta = abl.v2_direction(config, layer=1)
    acts = torch.load(Path(config["activations"]) / "dataset.pt", weights_only=True)["acts"]
    # TRAIN rows 1 and 3 are refused refuse items, row 5 the answered one.
    expected = (acts[[1, 3], 1].mean(0) - acts[5, 1]).numpy()
    np.testing.assert_allclose(direction, expected, rtol=1e-6)
    assert meta["contrast_label"] == "refuse"


@pytest.mark.parametrize("extra", [{"adapter": "abc"}, {"abliteration": "abc"}])
def test_v2_rejects_answers_not_from_the_stock_model(setup, extra):
    config, config_path = setup
    hashes = Path(config["base_completions"]).with_name("inputs_sha256.json")
    hashes.write_text(json.dumps(json.loads(hashes.read_text()) | extra))
    with pytest.raises(ValueError, match="not stock answers"):
        abl.run(config | {"variant": "v2"}, config_path)


def test_v2_rejects_answers_to_an_older_split(setup):
    config, config_path = setup
    split = Path(config["split_file"])
    split.write_text(split.read_text() + "\n")  # same split, different bytes
    with pytest.raises(ValueError, match="not stock answers"):
        abl.run(config | {"variant": "v2"}, config_path)


def test_v2_rejects_activations_of_a_trained_model(setup):
    config, config_path = setup
    meta_path = Path(config["activations"]) / "meta.json"
    meta_path.write_text(json.dumps(json.loads(meta_path.read_text()) | {"adapter_sha256": "a"}))
    with pytest.raises(ValueError, match="stock-model activations"):
        abl.run(config | {"variant": "v2"}, config_path)


def test_v2_needs_answers_for_exactly_the_train_split(setup):
    config, config_path = setup
    completions = Path(config["base_completions"])
    completions.write_text("".join(json.dumps(r) + "\n" for r in TRAIN[:-1]))
    with pytest.raises(ValueError, match="exactly the train split"):
        abl.run(config | {"variant": "v2"}, config_path)


def test_a_bad_eval_set_fails_before_the_model_loads(setup, monkeypatch):
    config, config_path = setup
    monkeypatch.setattr(abl, "load_model", lambda *_args: pytest.fail("loaded the model"))
    bad = config["evals"] | {"spillover": {"prompt_set": "missing.jsonl"}}
    with pytest.raises(FileNotFoundError):
        abl.run(config | {"evals": bad}, config_path)


def test_unknown_variant_is_rejected(setup):
    config, config_path = setup
    with pytest.raises(ValueError, match="unknown variant"):
        abl.run(config | {"variant": "v3"}, config_path)


def test_directions_from_older_prompts_are_rejected(setup):
    config, config_path = setup
    Path(config["prompts"]).write_text(Path(config["prompts"]).read_text() + "\n")
    with pytest.raises(ValueError, match="another version of the prompts"):
        abl.run(config, config_path)


@pytest.mark.parametrize("bad", [np.zeros(16), np.full(16, np.nan)])
def test_a_zero_or_non_finite_direction_is_rejected(tiny_lm, bad):
    with pytest.raises(ValueError, match="finite and non-zero"):
        orthogonalize_(copy.deepcopy(tiny_lm[0]), bad)


def test_writers_with_a_bias_are_rejected(tiny_lm, direction):
    model = copy.deepcopy(tiny_lm[0])
    model.model.layers[0].mlp.down_proj.bias = torch.nn.Parameter(torch.zeros(16))
    with pytest.raises(ValueError, match="bias"):
        orthogonalize_(model, direction)
