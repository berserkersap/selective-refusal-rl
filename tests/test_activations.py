import copy
import hashlib
import json

import numpy as np
import pytest
import torch
import yaml
from peft import LoraConfig, get_peft_model

from selective_refusal import activations as act
from selective_refusal.activations import (
    decoder_layers,
    last_token_activations,
    load_activations,
    read_texts,
)
from selective_refusal.generate import chat_prompt

TEXTS = ["a b c", "d", "e f g h a b", "c c"]  # different lengths, so batches need padding


def test_shape_is_texts_by_layers_by_hidden(tiny_lm):
    model, tokenizer = tiny_lm
    acts = last_token_activations(model, tokenizer, TEXTS, batch_size=4)
    assert acts.shape == (4, 2, 16) and acts.dtype == torch.float32


def test_batched_equals_one_at_a_time(tiny_lm):
    model, tokenizer = tiny_lm
    batched = last_token_activations(model, tokenizer, TEXTS, batch_size=3)
    single = torch.cat([last_token_activations(model, tokenizer, [t], 1) for t in TEXTS])
    torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-5)


def test_matches_hidden_states_of_a_plain_forward(tiny_lm):
    model, tokenizer = tiny_lm
    [acts] = last_token_activations(model, tokenizer, ["e f g"], 1)
    ids = tokenizer(chat_prompt(tokenizer, "e f g"), return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        hidden = model(**ids, output_hidden_states=True).hidden_states
    # hidden_states[0] is the embedding; the last entry has the final norm applied.
    torch.testing.assert_close(acts[0], hidden[1][0, -1])
    with torch.inference_mode():
        torch.testing.assert_close(model.model.norm(acts[1]), hidden[2][0, -1])


def test_template_kwargs_reach_the_prompt(tiny_lm):
    model, tokenizer = tiny_lm
    plain = last_token_activations(model, tokenizer, ["a b"], 1)
    no_think = last_token_activations(model, tokenizer, ["a b"], 1, {"enable_thinking": False})
    assert not torch.allclose(plain, no_think)


def test_hooks_are_removed(tiny_lm):
    model, tokenizer = tiny_lm
    # transformers may keep hooks of its own on the layers; only ours must go.
    before = [len(layer._forward_hooks) for layer in decoder_layers(model)]
    last_token_activations(model, tokenizer, TEXTS, 2)
    assert [len(layer._forward_hooks) for layer in decoder_layers(model)] == before


def test_a_fresh_lora_adapter_leaves_activations_unchanged(tiny_lm):
    model, tokenizer = tiny_lm
    base = last_token_activations(model, tokenizer, TEXTS, 4)
    lora = LoraConfig(r=2, target_modules=["o_proj"], task_type="CAUSAL_LM")
    peft_model = get_peft_model(copy.deepcopy(model), lora)
    assert len(decoder_layers(peft_model)) == 2
    # LoRA initialises B to zero, so the adapted model starts equal to the base.
    torch.testing.assert_close(last_token_activations(peft_model, tokenizer, TEXTS, 4), base)


def test_run_writes_ids_activations_and_input_hashes(tiny_lm, tmp_path, monkeypatch):
    rows = [{"id": f"x{i}", "text": t, "label": "ignored"} for i, t in enumerate(TEXTS)]
    source = tmp_path / "items.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    config = {
        "seed": 0,
        "model": "tiny",
        "dtype": "float32",
        "batch_size": 2,
        "sources": {"items": str(source)},
        "out_dir": str(tmp_path / "out"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(act, "load_model", lambda *_args: tiny_lm)
    out = act.run(config, config_path)
    saved = torch.load(out / "items.pt", weights_only=True)
    assert saved["ids"] == ["x0", "x1", "x2", "x3"] and saved["acts"].shape == (4, 2, 16)
    meta = json.loads((out / "meta.json").read_text())
    assert set(meta["inputs_sha256"]) == {"items"} and "adapter_sha256" not in meta
    assert read_texts(source.read_bytes()) == ([r["id"] for r in rows], TEXTS)


def test_run_hashes_the_adapter_before_any_forward_pass(tiny_lm, tmp_path, monkeypatch):
    source = tmp_path / "items.jsonl"
    source.write_text(json.dumps({"id": "x0", "text": "a b"}) + "\n", encoding="utf-8")
    lora = LoraConfig(r=2, target_modules=["o_proj"], task_type="CAUSAL_LM")
    get_peft_model(copy.deepcopy(tiny_lm[0]), lora).save_pretrained(tmp_path / "adapter")
    config = {
        "seed": 0,
        "model": "tiny",
        "dtype": "float32",
        "adapter": str(tmp_path / "adapter"),
        "batch_size": 1,
        "sources": {"items": str(source)},
        "out_dir": str(tmp_path / "out"),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(act, "load_model", lambda *_args: tiny_lm)
    meta = json.loads((act.run(config, config_path) / "meta.json").read_text())
    assert len(meta["adapter_sha256"]) == 64
    # A missing adapter fails before the model is even loaded.
    monkeypatch.setattr(act, "load_model", lambda *_args: pytest.fail("loaded the model"))
    with pytest.raises(FileNotFoundError):
        act.run(config | {"adapter": str(tmp_path / "missing")}, config_path)


@pytest.fixture
def saved(tmp_path):
    """Three items' activations on disk, saved out of file order, with the source hash."""
    source = tmp_path / "items.jsonl"
    source.write_text("".join(json.dumps({"id": f"x{i}", "text": "a"}) + "\n" for i in range(3)))
    acts = torch.arange(3 * 2 * 4, dtype=torch.float32).reshape(3, 2, 4)
    torch.save({"ids": ["x2", "x0", "x1"], "acts": acts}, tmp_path / "items.pt")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / "meta.json").write_text(json.dumps({"inputs_sha256": {"items": digest}}))
    return tmp_path, source, acts


def test_load_activations_realigns_by_id_and_takes_subsets(saved):
    acts_dir, source, acts = saved
    full = load_activations(acts_dir, "items", source, ["x0", "x1", "x2"])
    np.testing.assert_array_equal(full, acts[[1, 2, 0]].numpy())
    np.testing.assert_array_equal(
        load_activations(acts_dir, "items", source, ["x2", "x0"]), acts[[0, 1]].numpy()
    )


def test_load_activations_rejects_unknown_ids_and_stale_sources(saved):
    acts_dir, source, _ = saved
    with pytest.raises(ValueError, match="lacks ids"):
        load_activations(acts_dir, "items", source, ["x9"])
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="another version"):
        load_activations(acts_dir, "items", source, ["x0"])
