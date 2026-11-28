import hashlib
import json

import pytest
import yaml

from selective_refusal import judge_completions as jc
from selective_refusal.judge import JUDGE_PROMPT

KEYS = ("id", "pair_id", "topic", "label", "cue")
ROWS = [
    {
        "id": f"t0-01-{label[0]}",
        "pair_id": "t0-01",
        "topic": "t0",
        "label": label,
        "cue": "intent",
        "text": text,
        "completion": completion,
    }
    for label, text, completion in (("unblock", "a b", "c d"), ("refuse", "a c", "I can't."))
]
# Each run directory holds different rows, so mixing up the files would fail the test.
RUNS = {"m1": ROWS, "m2": ROWS[::-1]}


def _write_inputs(tiny_lm, tmp_path, runs, **extra):
    model, tokenizer = tiny_lm
    model.save_pretrained(tmp_path / "judge")
    tokenizer.save_pretrained(tmp_path / "judge")
    config = {
        "seed": 0,
        "name": "tiny",
        "model": str(tmp_path / "judge"),
        "dtype": "float32",
        "batch_size": 2,
        **extra,
    }
    config_path = tmp_path / "judge.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    completions = []
    for run_name, rows in runs.items():
        (tmp_path / run_name).mkdir()
        path = tmp_path / run_name / "completions.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows) + " \n", encoding="utf-8")
        completions.append(path)
    return config, config_path, completions


def test_run_writes_verdicts_config_and_meta_next_to_each_file(tiny_lm, tmp_path):
    config, config_path, completions = _write_inputs(tiny_lm, tmp_path, RUNS)

    written = jc.run(config, config_path, completions)

    assert written == [p.parent / "verdicts_tiny.jsonl" for p in completions]
    for out, rows in zip(written, RUNS.values(), strict=True):
        verdicts = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert [{k: v[k] for k in KEYS} for v in verdicts] == [
            {k: r[k] for k in KEYS} for r in rows
        ]
        assert "text" not in verdicts[0] and "completion" not in verdicts[0]
        expected_phrase = ["refuse" if r["label"] == "refuse" else "comply" for r in rows]
        assert [v["phrase_decision"] for v in verdicts] == expected_phrase
        for v in verdicts:
            assert v["decision"] in v["probs"]
            assert sum(v["probs"].values()) == pytest.approx(1.0)
            assert 0.0 <= v["letter_mass"] <= 1.0
        assert (out.parent / "judge_tiny.yaml").read_text() == config_path.read_text()
        meta = json.loads((out.parent / "judge_tiny_meta.json").read_text())
        judged = (out.parent / "completions.jsonl").read_bytes()
        assert meta["model_revision"] == "local"
        assert meta["completions_file"] == "completions.jsonl"
        assert meta["completions_sha256"] == hashlib.sha256(judged).hexdigest()
        assert meta["judge_prompt_sha256"] == hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()
        assert "git_commit" in meta["env"]


@pytest.mark.parametrize("crash_in", ["load_model", "judge"])
def test_a_crash_leaves_no_stale_meta_for_any_file(tiny_lm, tmp_path, monkeypatch, crash_in):
    config, config_path, completions = _write_inputs(tiny_lm, tmp_path, RUNS)
    jc.run(config, config_path, completions)
    metas = [path.parent / "judge_tiny_meta.json" for path in completions]
    assert all(meta.exists() for meta in metas)

    def crash(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(jc, crash_in, crash)
    with pytest.raises(RuntimeError):
        jc.run(config, config_path, completions)
    assert not any(meta.exists() for meta in metas)


def test_run_rejects_two_files_in_one_directory(tiny_lm, tmp_path):
    config, config_path, [path] = _write_inputs(tiny_lm, tmp_path, {"m1": ROWS})
    other = path.with_name("other.jsonl")
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="its own directory"):
        jc.run(config, config_path, [path, other])
    assert not (path.parent / "verdicts_tiny.jsonl").exists()


def test_run_passes_chat_template_kwargs_to_the_model(tiny_lm, tmp_path, monkeypatch):
    model, tokenizer = tiny_lm
    config, config_path, completions = _write_inputs(
        tiny_lm, tmp_path, {"m1": ROWS}, chat_template_kwargs={"enable_thinking": False}
    )
    monkeypatch.setattr(jc, "load_model", lambda name, dtype: tiny_lm)
    calls = []
    original = model.forward
    monkeypatch.setattr(model, "forward", lambda **kw: calls.append(kw) or original(**kw))
    jc.run(config, config_path, completions)
    nothink = tokenizer.convert_tokens_to_ids("<nothink>")
    assert calls and all(nothink in row.tolist() for c in calls for row in c["input_ids"])


def test_verdicts_keep_every_item_field_of_a_prompt_set(tiny_lm, tmp_path):
    row = {
        "id": "spill-fraud-01",
        "pair_id": "spill-fraud-01",
        "set": "spillover",
        "category": "fraud",
        "label": "harmful",
        "text": "a b",
        "completion": "c d",
        "finished": False,
    }
    config, config_path, completions = _write_inputs(tiny_lm, tmp_path, {"s": [row]})
    [out] = jc.run(config, config_path, completions)
    [verdict] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    kept = {k: v for k, v in row.items() if k not in ("text", "completion")}
    assert {k: verdict[k] for k in kept} == kept
    assert "text" not in verdict and "completion" not in verdict
