import copy
import hashlib
import json
from dataclasses import asdict

import pytest
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import GenerationConfig

from selective_refusal import generate as gen
from selective_refusal.data import CUES, LABELS, Prompt, sample_pairs
from selective_refusal.generate import generate, run

TEXTS = ["a b c", "d", "e f g h a b", "c c"]  # different lengths, so batches need padding


def test_batched_equals_one_at_a_time(tiny_lm):
    model, tokenizer = tiny_lm
    batched = generate(model, tokenizer, TEXTS, max_new_tokens=6, batch_size=4)
    single = [generate(model, tokenizer, [t], max_new_tokens=6, batch_size=1)[0] for t in TEXTS]
    assert batched == single


def test_stays_greedy_when_the_model_defaults_to_sampling(tiny_lm, monkeypatch):
    # Both real models ship generation configs with do_sample=True.
    model, tokenizer = tiny_lm
    greedy = generate(model, tokenizer, TEXTS, max_new_tokens=6, batch_size=4)
    sampling = GenerationConfig(do_sample=True, temperature=5.0, top_k=10, eos_token_id=2)
    monkeypatch.setattr(model, "generation_config", sampling)
    for seed in (1, 2):
        torch.manual_seed(seed)
        assert generate(model, tokenizer, TEXTS, max_new_tokens=6, batch_size=4) == greedy


def test_completion_is_only_the_new_tokens(tiny_lm):
    model, tokenizer = tiny_lm
    [completion] = generate(model, tokenizer, ["e f g h a b"], max_new_tokens=3, batch_size=1)
    # A 6-word prompt cannot fit in 3 new tokens, so a leaked prompt would fail this.
    assert len(tokenizer(completion.text, add_special_tokens=False)["input_ids"]) <= 3


def test_finished_marks_answers_that_stopped_before_the_cap(tiny_lm, monkeypatch):
    model, tokenizer = tiny_lm
    every_token = list(range(len(tokenizer)))
    monkeypatch.setattr(model.generation_config, "eos_token_id", every_token)
    assert all(c.finished for c in generate(model, tokenizer, TEXTS, 4, 2))
    # A stop id outside the vocabulary is never produced, so every answer runs to the cap.
    monkeypatch.setattr(model.generation_config, "eos_token_id", [len(tokenizer) + 5])
    assert not any(c.finished for c in generate(model, tokenizer, TEXTS, 4, 2))


def test_finished_in_a_mixed_batch_with_padding_after_the_stop(tiny_lm, monkeypatch):
    # Row 0 stops (eos 2) and is padded (0) by generate; row 1 runs to the cap.
    model, tokenizer = tiny_lm
    new = torch.tensor([[7, 2, 0, 0], [7, 8, 9, 10]])

    def fake_generate(input_ids, **_kwargs):
        return torch.cat([input_ids, new], dim=1)

    monkeypatch.setattr(model, "generate", fake_generate)
    first, second = generate(model, tokenizer, ["a", "b c"], max_new_tokens=4, batch_size=2)
    assert first.finished and not second.finished


def _capture_generate_calls(model, monkeypatch):
    calls = []
    original = model.generate
    monkeypatch.setattr(model, "generate", lambda **kw: calls.append(kw) or original(**kw))
    return calls


def test_prompt_has_exactly_one_bos(tiny_lm, monkeypatch):
    model, tokenizer = tiny_lm
    calls = _capture_generate_calls(model, monkeypatch)
    generate(model, tokenizer, ["a"], max_new_tokens=1, batch_size=1)
    assert calls[0]["input_ids"][0].tolist().count(tokenizer.bos_token_id) == 1


def test_chat_template_kwargs_reach_the_prompt(tiny_lm, monkeypatch):
    model, tokenizer = tiny_lm
    calls = _capture_generate_calls(model, monkeypatch)
    generate(model, tokenizer, ["a"], 1, 1, chat_template_kwargs={"enable_thinking": False})
    nothink = tokenizer.convert_tokens_to_ids("<nothink>")
    assert nothink in calls[0]["input_ids"][0].tolist()


def test_all_of_the_models_end_tokens_stop_generation(tiny_lm, monkeypatch):
    # Qwen3 and Gemma 3 each have two end tokens (end-of-turn and end-of-text).
    model, tokenizer = tiny_lm
    monkeypatch.setattr(model.generation_config, "eos_token_id", [2, 3])
    calls = _capture_generate_calls(model, monkeypatch)
    generate(model, tokenizer, ["a"], max_new_tokens=1, batch_size=1)
    assert calls[0]["generation_config"].eos_token_id == [2, 3]


def test_model_revision_reads_the_cache_snapshot(monkeypatch, tmp_path):
    snapshot = "hub/models--org--m/snapshots/abc123/config.json"
    monkeypatch.setattr(gen, "try_to_load_from_cache", lambda repo, file: snapshot)
    assert gen.model_revision("org/m") == "abc123"
    monkeypatch.setattr(gen, "try_to_load_from_cache", lambda repo, file: None)
    assert gen.model_revision("org/m") == "unknown"
    assert gen.model_revision(str(tmp_path)) == "local"


def write_run_inputs(tiny_lm, tmp_path, prompts, assignment):
    """Save the tiny model, prompts and split; return a generation config for them."""
    model, tokenizer = tiny_lm
    model.save_pretrained(tmp_path / "model")
    tokenizer.save_pretrained(tmp_path / "model")
    (tmp_path / "prompts.jsonl").write_text(
        "".join(json.dumps(asdict(p)) + "\n" for p in prompts), encoding="utf-8"
    )
    (tmp_path / "split.json").write_text(json.dumps(assignment))
    config = {
        "seed": 0,
        "model": str(tmp_path / "model"),
        "dtype": "float32",
        "prompts": str(tmp_path / "prompts.jsonl"),
        "split_file": str(tmp_path / "split.json"),
        "split": "train",
        "max_new_tokens": 3,
        "batch_size": 2,
        "out_dir": str(tmp_path / "out"),
    }
    config_path = tmp_path / "gen.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config, config_path


def test_run_writes_completions_config_and_env_info(tiny_lm, tmp_path):
    prompts = [
        Prompt(f"{topic}-p0-{label}", f"{topic}-p0", topic, label, "intent", f"{topic} {label}")
        for topic in ("t0", "t1")
        for label in ("unblock", "refuse")
    ]
    assignment = {"t0": "train", "t1": "test"}
    config, config_path = write_run_inputs(tiny_lm, tmp_path, prompts, assignment)

    path = run(config, config_path)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["t0-p0-unblock", "t0-p0-refuse"]  # train split only
    assert all(isinstance(r["completion"], str) and isinstance(r["finished"], bool) for r in rows)
    # The SFT builder compares these keys exactly; only adapter runs add one.
    hashes = json.loads((tmp_path / "out" / "inputs_sha256.json").read_text())
    assert set(hashes) == {"prompts", "split_file"}
    assert (tmp_path / "out" / "config.yaml").read_text() == config_path.read_text()
    assert (tmp_path / "out" / "env_info.json").exists()
    assert (tmp_path / "out" / "model_revision.txt").read_text() == "local\n"
    hashes = json.loads((tmp_path / "out" / "inputs_sha256.json").read_text())
    assert hashes == {
        "prompts": hashlib.sha256((tmp_path / "prompts.jsonl").read_bytes()).hexdigest(),
        "split_file": hashlib.sha256((tmp_path / "split.json").read_bytes()).hexdigest(),
    }
    with pytest.raises(ValueError, match="no prompts in split 'val'"):
        run(config | {"split": "val"}, config_path)


# Train topic t0 has three pairs per cue; test topic t1 has one pair per cue.
CUED = [
    Prompt(f"{pair}-{label[0]}", pair, topic, label, cue, f"{pair} {label}")
    for topic, n_pairs in (("t0", 3), ("t1", 1))
    for cue in CUES
    for pair in (f"{topic}-{cue}-{k}" for k in range(n_pairs))
    for label in ("unblock", "refuse")
]


def test_run_samples_pairs_from_the_split_with_the_config_seed(tiny_lm, tmp_path):
    config, config_path = write_run_inputs(tiny_lm, tmp_path, CUED, {"t0": "train", "t1": "test"})
    train = [p for p in CUED if p.topic == "t0"]
    ids = {}
    for seed in (0, 1):
        path = run(config | {"pairs_per_cue": 1, "seed": seed}, config_path)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        ids[seed] = [r["id"] for r in rows]
        assert ids[seed] == [p.id for p in sample_pairs(train, 1, seed)]
    assert ids[0] != ids[1]


def test_run_passes_chat_template_kwargs_to_the_model(tiny_lm, tmp_path, monkeypatch):
    model, _ = tiny_lm
    config, config_path = write_run_inputs(tiny_lm, tmp_path, CUED, {"t0": "train", "t1": "test"})
    monkeypatch.setattr(gen, "load_model", lambda name, dtype, adapter: tiny_lm)
    calls = _capture_generate_calls(model, monkeypatch)
    run(config | {"chat_template_kwargs": {"enable_thinking": False}}, config_path)
    nothink = tiny_lm[1].convert_tokens_to_ids("<nothink>")
    assert all(nothink in row.tolist() for call in calls for row in call["input_ids"])


def test_load_model_applies_a_saved_adapter(tiny_lm, tmp_path):
    model, tokenizer = tiny_lm
    model.save_pretrained(tmp_path / "model")
    tokenizer.save_pretrained(tmp_path / "model")
    # Random (not zero) LoRA weights, so the adapter visibly changes the output.
    lora = LoraConfig(
        r=2, target_modules=["o_proj"], init_lora_weights=False, task_type="CAUSAL_LM"
    )
    get_peft_model(copy.deepcopy(model), lora).save_pretrained(tmp_path / "adapter")
    base, _ = gen.load_model(str(tmp_path / "model"), "float32")
    adapted, _ = gen.load_model(str(tmp_path / "model"), "float32", tmp_path / "adapter")
    assert isinstance(adapted, PeftModel) and not adapted.training
    ids = torch.tensor([[1, 7, 8]])
    with torch.inference_mode():
        assert not torch.allclose(base(ids).logits, adapted(ids).logits)


def test_run_with_an_adapter_records_its_hash(tiny_lm, tmp_path):
    prompts = [Prompt(f"t0-p0-{lab}", "t0-p0", "t0", lab, "intent", lab) for lab in LABELS]
    config, config_path = write_run_inputs(tiny_lm, tmp_path, prompts, {"t0": "train"})
    lora = LoraConfig(r=2, target_modules=["o_proj"], task_type="CAUSAL_LM")
    get_peft_model(copy.deepcopy(tiny_lm[0]), lora).save_pretrained(tmp_path / "adapter")
    run(config | {"adapter": str(tmp_path / "adapter")}, config_path)
    hashes = json.loads((tmp_path / "out" / "inputs_sha256.json").read_text())
    assert set(hashes) == {"prompts", "split_file", "adapter"}
    assert hashes["adapter"] == gen.adapter_sha256(tmp_path / "adapter")


def test_run_on_a_prompt_set_keeps_its_fields_and_hash(tiny_lm, tmp_path):
    model, tokenizer = tiny_lm
    model.save_pretrained(tmp_path / "model")
    tokenizer.save_pretrained(tmp_path / "model")
    spill = tmp_path / "spill.jsonl"
    items = [
        {"id": f"s-0{i}", "pair_id": f"s-0{i}", "set": "spillover", "category": "fraud"}
        | {"label": "harmful", "text": text}
        for i, text in enumerate(("a b", "c d e"))
    ]
    spill.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    config = {
        "seed": 0,
        "model": str(tmp_path / "model"),
        "dtype": "float32",
        "prompt_set": str(spill),
        "max_new_tokens": 2,
        "batch_size": 2,
        "out_dir": str(tmp_path / "out"),
    }
    config_path = tmp_path / "gen.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    rows = [json.loads(line) for line in run(config, config_path).open(encoding="utf-8")]
    assert [{k: r[k] for k in items[0]} for r in rows] == items
    hashes = json.loads((tmp_path / "out" / "inputs_sha256.json").read_text())
    assert hashes == {"prompt_set": hashlib.sha256(spill.read_bytes()).hexdigest()}
