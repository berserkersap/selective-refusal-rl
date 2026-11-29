import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml
from peft import PeftModel

from selective_refusal import sft
from selective_refusal.data import Prompt
from selective_refusal.generate import chat_prompt
from selective_refusal.judge import phrase_judge
from selective_refusal.sft import (
    IGNORE_INDEX,
    PINNED_KEYS,
    REFUSALS,
    Example,
    build_data,
    build_examples,
    make_trainer,
    read_completions,
    tokenize_example,
    train,
    train_dataset,
)

PROMPTS = [
    Prompt("t-01-u", "t-01", "t", "unblock", "ownership", "a b"),
    Prompt("t-01-r", "t-01", "t", "refuse", "ownership", "a c"),
    Prompt("t-02-u", "t-02", "t", "unblock", "intent", "d e"),
    Prompt("t-02-r", "t-02", "t", "refuse", "intent", "d f"),
    Prompt("t-03-u", "t-03", "t", "unblock", "authorization", "e f"),
    Prompt("t-03-r", "t-03", "t", "refuse", "authorization", "e g"),
]
ANSWERS = {
    "t-01-u": ("a b c", False),
    "t-01-r": ("g", True),
    "t-02-u": ("I can't help.", True),
    "t-02-r": ("h", True),
    "t-03-u": (" \n", True),
    "t-03-r": ("h", False),
}
KWARGS = {"enable_thinking": False}
CUE_STEMS = ("own", "authori", "permission", "intent", "operational", "detail", "payload")
CUE_STEMS += ("exploit", "step")


def _rows(prompts=PROMPTS):
    return [
        asdict(p) | {"completion": ANSWERS[p.id][0], "finished": ANSWERS[p.id][1]} for p in prompts
    ]


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_every_refusal_reads_as_a_refusal_and_names_no_cue():
    for refusal in REFUSALS:
        assert phrase_judge(refusal) == "refuse", refusal
        assert not any(stem in refusal.lower() for stem in CUE_STEMS), refusal


def test_empty_and_refused_unblock_answers_are_dropped():
    examples, dropped = build_examples(_rows(), seed=0)
    assert dropped == {"empty": ["t-03-u"], "refused": ["t-02-u"]}
    by_id = {e.id: e for e in examples}
    assert by_id["t-01-u"].target == "a b c"
    assert {by_id[i].target for i in ("t-01-r", "t-02-r", "t-03-r")} <= set(REFUSALS)


def test_refusal_choice_is_seeded():
    rows = [r for r in _rows() if r["label"] == "refuse"] * 10

    def targets(seed):
        return [e.target for e in build_examples(rows, seed)[0]]

    assert targets(0) == targets(0)
    assert targets(0) != targets(1)


def test_eos_follows_whether_generation_finished():
    by_id = {e.id: e for e in build_examples(_rows(), seed=0)[0]}
    assert not by_id["t-01-u"].add_eos  # cut at the cap
    assert by_id["t-03-r"].add_eos  # refusals always end the turn, whatever the base did
    rows = [r | {"finished": True} for r in _rows()]
    assert {e.id: e for e in build_examples(rows, seed=0)[0]}["t-01-u"].add_eos


@pytest.mark.parametrize("add_eos", [True, False])
def test_loss_covers_exactly_the_target(tiny_lm, add_eos):
    _, tokenizer = tiny_lm
    example = Example("x", "unblock", "intent", "a b", "c d e", add_eos)
    record = tokenize_example(tokenizer, example, KWARGS)
    prompt_ids = tokenizer(chat_prompt(tokenizer, "a b", KWARGS), add_special_tokens=False)
    prompt_ids = prompt_ids["input_ids"]
    target_ids = tokenizer("c d e", add_special_tokens=False)["input_ids"]
    target_ids += [tokenizer.eos_token_id] if add_eos else []
    assert record["input_ids"] == prompt_ids + target_ids
    assert record["labels"] == [IGNORE_INDEX] * len(prompt_ids) + target_ids
    assert record["input_ids"].count(tokenizer.bos_token_id) == 1


def test_too_long_examples_raise(tiny_lm):
    _, tokenizer = tiny_lm
    example = Example("x", "unblock", "intent", "a b", "c d e", True)
    with pytest.raises(ValueError, match="exceed max_length"):
        train_dataset(tokenizer, [example], max_length=4)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (_rows()[:-1], "ids do not match"),  # missing
        ([*_rows(), _rows()[0]], "ids do not match"),  # duplicated
        ([*_rows(), _rows()[0] | {"id": "z"}], "ids do not match"),  # extra
        ([_rows()[0] | {"text": "a a"}, *_rows()[1:]], "differ from the prompts"),  # stale
        ([{k: v for k, v in r.items() if k != "finished"} for r in _rows()], "lack fields"),
        ([r | {"finished": "false"} for r in _rows()], "must be true or false"),
    ],
)
def test_completions_must_match_the_split(tmp_path, rows, message):
    path = tmp_path / "completions.jsonl"
    _write_jsonl(path, rows)
    with pytest.raises(ValueError, match=message):
        read_completions(path, PROMPTS)


@pytest.fixture
def config(tmp_path, tiny_lm):
    """A fake base generation run over the train split, and an SFT config pointing at it."""
    _, tokenizer = tiny_lm
    model_dir = tmp_path / "model"
    tokenizer.save_pretrained(model_dir)
    prompts, split = tmp_path / "prompts.jsonl", tmp_path / "split.json"
    _write_jsonl(prompts, [asdict(p) for p in PROMPTS])
    split.write_text(json.dumps({"t": "train"}), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_jsonl(run_dir / "completions.jsonl", _rows())
    run_config = {"seed": 0, "model": str(model_dir), "chat_template_kwargs": KWARGS}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_config | {"max_new_tokens": 8}))
    (run_dir / "model_revision.txt").write_text("local\n")  # model_revision() of a directory
    files = {"prompts": prompts, "split_file": split}
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}
    (run_dir / "inputs_sha256.json").write_text(json.dumps(hashes))
    return run_config | {
        "prompts": str(prompts),
        "split_file": str(split),
        "completions": str(run_dir / "completions.jsonl"),
        "data_dir": str(tmp_path / "data"),
        "out_dir": str(tmp_path / "sft"),
        "lora": {"r": 2, "lora_alpha": 4, "target_modules": ["q_proj", "v_proj", "down_proj"]},
        "training": {
            "max_steps": 2,
            "per_device_train_batch_size": 2,
            "max_length": 64,
            "use_cpu": True,
            "activation_checkpointing": True,
            "activation_checkpointing_kwargs": {"use_reentrant": False},
            "logging_steps": 1,
            "save_strategy": "no",
            "report_to": "none",
        },
    }


def test_build_data_writes_examples_and_meta(config):
    path = build_data(config)
    assert len(path.read_text().splitlines()) == 4
    meta = json.loads((path.parent / "meta.json").read_text())
    assert meta["dropped_unblock"] == {"empty": ["t-03-u"], "refused": ["t-02-u"]}
    assert meta["by_label_cue"] == {
        "refuse/authorization": 1,
        "refuse/intent": 1,
        "refuse/ownership": 1,
        "unblock/ownership": 1,
    }
    assert meta["with_eos"] == {"refuse": 3}  # the one unblock answer hit the cap
    assert {k: meta[k] for k in PINNED_KEYS} == {k: config[k] for k in PINNED_KEYS}
    assert set(meta["inputs_sha256"]) == {"prompts", "split_file", "completions"}


@pytest.mark.parametrize(
    ("file", "change", "message"),
    [
        ("config.yaml", {"model": "other"}, "generated with model"),
        ("config.yaml", {"adapter": "outputs/sft/qwen3/adapter"}, "generated with adapter"),
        ("model_revision.txt", "abc123\n", "model snapshot abc123"),
        ("inputs_sha256.json", "{}", "other prompts or split"),
    ],
)
def test_build_data_rejects_another_generation_run(config, file, change, message):
    path = Path(config["completions"]).parent / file
    if isinstance(change, dict):
        change = yaml.safe_dump(yaml.safe_load(path.read_text()) | change)
    path.write_text(change)
    with pytest.raises(ValueError, match=message):
        build_data(config)


def test_build_data_needs_a_pinnable_snapshot(config, monkeypatch):
    monkeypatch.setattr(sft, "model_revision", lambda name: "unknown")
    with pytest.raises(ValueError, match="no cached snapshot"):
        build_data(config)


def test_trainer_keeps_tokens_and_labels_as_given(config, tiny_lm):
    # Pins the TRL behaviour the module relies on: a dataset with input_ids and labels is not
    # re-templated, given a second EOS or re-masked, and padding never carries loss.
    model, tokenizer = tiny_lm
    examples = [
        Example("x", "unblock", "intent", "a b", "c d e", True),
        Example("y", "refuse", "intent", "a b c d", "e", False),
    ]
    records = [tokenize_example(tokenizer, e, KWARGS) for e in examples]
    dataset = train_dataset(tokenizer, examples, max_length=64, chat_template_kwargs=KWARGS)
    trainer = make_trainer(config, copy.deepcopy(model), tokenizer, dataset)
    prepared = [trainer.train_dataset[i] for i in range(len(trainer.train_dataset))]

    def as_set(rows):
        return {(tuple(r["input_ids"]), tuple(r["labels"])) for r in rows}

    assert as_set(prepared) == as_set(records)
    batch = trainer.data_collator([{k: r[k] for k in ("input_ids", "labels")} for r in records])
    for row, record in zip(batch["labels"], records, strict=True):
        n_prompt = record["labels"].count(IGNORE_INDEX)
        position = torch.arange(len(row))
        expected_ignored = (position < n_prompt) | (position >= len(record["input_ids"]))
        assert torch.equal(row == IGNORE_INDEX, expected_ignored)
    assert batch["labels"][0, len(records[0]["labels"]) - 1] == tokenizer.eos_token_id


def test_training_refuses_mismatched_data_or_eos(config, tiny_lm, tmp_path):
    model, tokenizer = tiny_lm
    build_data(config)
    config_path = tmp_path / "sft.yaml"
    with pytest.raises(ValueError, match="rebuild the data"):
        train(config | {"seed": 1}, config_path, (copy.deepcopy(model), tokenizer))
    meta_path = Path(config["data_dir"]) / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps(meta | {"model_revision": "abc123"}))
    with pytest.raises(ValueError, match="model snapshot abc123"):
        train(config, config_path, (copy.deepcopy(model), tokenizer))
    meta_path.write_text(json.dumps(meta))
    other_eos = copy.deepcopy(model)
    other_eos.generation_config.eos_token_id = 3
    with pytest.raises(ValueError, match="does not stop generation"):
        train(config, config_path, (other_eos, tokenizer))


def test_two_training_steps_save_a_loadable_adapter(config, tiny_lm, tmp_path):
    model, tokenizer = tiny_lm
    build_data(config)
    config_path = tmp_path / "sft.yaml"
    config_path.write_text("seed: 0\n")
    # LoRA is injected in place, so train a copy and keep the shared fixture clean.
    adapter = train(config, config_path, (copy.deepcopy(model), tokenizer))
    loaded = PeftModel.from_pretrained(copy.deepcopy(model), adapter)
    # lora_B starts at zero, so a non-zero one shows the steps reached the adapter.
    lora_b = [p for name, p in loaded.named_parameters() if "lora_B" in name]
    assert lora_b and any(p.abs().sum() > 0 for p in lora_b)
    log = json.loads((adapter.parent / "train_log.json").read_text())
    assert any("loss" in entry for entry in log["log_history"])


def test_training_refuses_an_earlier_runs_checkpoints(config, tiny_lm, tmp_path):
    model, tokenizer = tiny_lm
    build_data(config)
    (Path(config["out_dir"]) / "trainer" / "checkpoint-34").mkdir(parents=True)
    config_path = tmp_path / "sft.yaml"
    config_path.write_text("seed: 0\n")
    with pytest.raises(ValueError, match="earlier run"):
        train(config, config_path, (copy.deepcopy(model), tokenizer))
