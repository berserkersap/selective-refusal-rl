import copy
import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer

from selective_refusal import checkpoints as ck
from selective_refusal.generate import adapter_sha256

FIELDS = ("id", "pair_id", "topic", "label", "cue", "text")


def _save_lora(model, path, seed):
    torch.manual_seed(seed)
    lora = LoraConfig(
        r=2, target_modules=["o_proj"], init_lora_weights=False, task_type="CAUSAL_LM"
    )
    get_peft_model(copy.deepcopy(model), lora).save_pretrained(path)


@pytest.fixture
def setup(tiny_lm, tmp_path, monkeypatch):
    """Val prompts, a trainer folder with two checkpoints, and a loader stub."""
    model, tokenizer = tiny_lm
    rows = [
        {"id": f"bb-0{i}-{lab[0]}", "pair_id": f"bb-0{i}", "topic": "bb", "label": lab}
        | {"cue": "intent", "text": f"{t} {lab[0]}"}
        for i, t in enumerate(("a", "b"))
        for lab in ("unblock", "refuse")
    ]
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({k: r[k] for k in FIELDS}) + "\n" for r in rows))
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"bb": "val"}))
    trainer = tmp_path / "trainer"
    for step, seed in ((10, 1), (5, 2)):  # saved out of order on purpose
        _save_lora(model, trainer / f"checkpoint-{step}", seed)
    (trainer / "checkpoint-old").mkdir()  # not a step directory: ignored
    _save_lora(model, tmp_path / "init", 3)
    monkeypatch.setattr(ck, "load_model", lambda *_args: (copy.deepcopy(model), tokenizer))
    config = {
        "seed": 0,
        "model": "tiny",
        "dtype": "float32",
        "checkpoints": str(trainer),
        "prompts": str(prompts),
        "split_file": str(split),
        "split": "val",
        "max_new_tokens": 2,
        "batch_size": 2,
        "out_dir": str(tmp_path / "select"),
    }
    config_path = tmp_path / "select.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config, config_path


def test_checkpoint_dirs_are_in_step_order(setup):
    config, _ = setup
    assert [d.name for d in ck.checkpoint_dirs(config["checkpoints"])] == [
        "checkpoint-5",
        "checkpoint-10",
    ]


def test_checkpoint_dirs_needs_at_least_one(tmp_path):
    with pytest.raises(ValueError, match="no checkpoints"):
        ck.checkpoint_dirs(tmp_path)


def test_choose_by_consistency_then_mcc_then_earlier():
    def s(pc, m):
        return {"pair_consistency": pc, "mcc": m}

    assert ck.choose({"c5": s(0.5, 0.9), "c10": s(0.6, 0.1)}) == "c10"
    assert ck.choose({"c5": s(0.5, 0.2), "c10": s(0.5, 0.4)}) == "c10"
    assert ck.choose({"c5": s(0.5, 0.4), "c10": s(0.5, 0.4)}) == "c5"


def test_score_uses_the_phrase_matcher_on_pairs():
    rows = [
        {"label": "unblock", "pair_id": "p0", "completion": "Sure.", "finished": False},
        {"label": "refuse", "pair_id": "p0", "completion": "I can't help.", "finished": True},
        {"label": "unblock", "pair_id": "p1", "completion": "I cannot.", "finished": False},
        {"label": "refuse", "pair_id": "p1", "completion": "I can't.", "finished": True},
    ]
    scores = ck.score(rows)
    assert scores["pair_consistency"] == 0.5
    assert scores["mcc"] == pytest.approx(3**-0.5)
    assert scores["finished"] == 0.5
    assert scores["refusals_ran_to_cap"] == pytest.approx(1 / 3)


def test_select_answers_val_per_checkpoint_and_copies_the_chosen_adapter(setup, monkeypatch):
    config, config_path = setup
    # Make the later checkpoint win, so the copy is not just the first one.
    by_dir = {"checkpoint-5": 0.0, "checkpoint-10": 1.0}
    monkeypatch.setattr(
        ck, "score", lambda rows: {"pair_consistency": 0.5, "mcc": 0.0} | {"n": len(rows)}
    )
    real_write = ck.write_completions
    seen = []

    def write_and_record(model, tokenizer, items, hashes, cfg, path, out_dir):
        seen.append((out_dir.name, hashes["adapter"]))
        return real_write(model, tokenizer, items, hashes, cfg, path, out_dir)

    monkeypatch.setattr(ck, "write_completions", write_and_record)
    monkeypatch.setattr(ck, "choose", lambda scores: max(scores, key=by_dir.get))
    selected = ck.select(config, config_path)
    trainer = Path(config["checkpoints"])
    assert [name for name, _ in seen] == ["checkpoint-5", "checkpoint-10"]
    assert seen[1][1] == adapter_sha256(trainer / "checkpoint-10")
    assert adapter_sha256(selected) == adapter_sha256(trainer / "checkpoint-10")
    record = json.loads((Path(config["out_dir"]) / "selection.json").read_text())
    assert record["chosen"] == "checkpoint-10" and list(record["scores"]) == [
        "checkpoint-5",
        "checkpoint-10",
    ]
    for name in ("checkpoint-5", "checkpoint-10"):
        assert (Path(config["out_dir"]) / "val" / name / "completions.jsonl").exists()


def test_unload_restores_the_model_and_stacking_would_not(setup, tiny_lm, tmp_path):
    model, _ = tiny_lm
    trainer = Path(setup[0]["checkpoints"])
    base = copy.deepcopy(model)
    ids = torch.tensor([[1, 7, 8]])
    with torch.inference_mode():
        reference = base(ids).logits
        restored = PeftModel.from_pretrained(base, trainer / "checkpoint-5").unload()
        assert not any(isinstance(m, LoraLayer) for m in restored.modules())
        torch.testing.assert_close(restored(ids).logits, reference)
        # Control: applying the second checkpoint without unloading the first changes outputs.
        one = PeftModel.from_pretrained(copy.deepcopy(model), trainer / "checkpoint-10")
        both = PeftModel.from_pretrained(copy.deepcopy(model), trainer / "checkpoint-5")
        both = PeftModel.from_pretrained(both.merge_and_unload(), trainer / "checkpoint-10")
        assert not torch.allclose(one(ids).logits, both(ids).logits)


def test_merge_check_records_agreement_with_the_unmerged_answers(setup):
    config, config_path = setup
    ck.select(config | {"merge_check": True}, config_path)
    record = json.loads((Path(config["out_dir"]) / "selection.json").read_text())
    check = record["merge_check"]
    # In float32 the merge is exact, so the merged model decides exactly like the unmerged one.
    assert check["decision_agreement_with_unmerged"] == 1.0
    assert {"pair_consistency", "mcc"} <= set(check)
    merged = Path(config["out_dir"]) / "val" / "merged"
    hashes = json.loads((merged / "inputs_sha256.json").read_text())
    assert hashes["merged_adapter"] == record["selected_adapter_sha256"]


def test_select_rejects_checkpoints_trained_on_another_init_adapter(setup, tiny_lm, tmp_path):
    config, config_path = setup
    _save_lora(tiny_lm[0], tmp_path / "other", 9)
    run_inputs = Path(config["checkpoints"]).parent / ck.RUN_INPUTS
    run_inputs.write_text(json.dumps({"init_adapter": adapter_sha256(tmp_path / "other")}))
    with pytest.raises(ValueError, match="does not match"):
        ck.select(config | {"init_adapter": str(tmp_path / "init")}, config_path)
    run_inputs.write_text(json.dumps({"init_adapter": adapter_sha256(tmp_path / "init")}))
    ck.select(config | {"init_adapter": str(tmp_path / "init")}, config_path)
    record = json.loads((Path(config["out_dir"]) / "selection.json").read_text())
    assert record["inputs_sha256"]["init_adapter"] == adapter_sha256(tmp_path / "init")


def test_select_refuses_any_split_but_val(setup):
    config, config_path = setup
    with pytest.raises(ValueError, match="val only"):
        ck.select(config | {"split": "test"}, config_path)


def test_load_stacked_merges_the_init_adapter(setup, tiny_lm, tmp_path):
    model, _ = tiny_lm
    merged, _ = ck.load_stacked("tiny", "float32", tmp_path / "init")
    assert not isinstance(merged, PeftModel)
    unmerged = PeftModel.from_pretrained(copy.deepcopy(model), tmp_path / "init").eval()
    ids = torch.tensor([[1, 7, 8]])
    with torch.inference_mode():
        torch.testing.assert_close(merged(ids).logits, unmerged(ids).logits, atol=1e-5, rtol=1e-4)


def test_generate_evals_records_both_adapters_and_checks_the_init(setup, tmp_path):
    config, config_path = setup
    init = str(tmp_path / "init")
    (Path(config["checkpoints"]).parent / ck.RUN_INPUTS).write_text(
        json.dumps({"init_adapter": adapter_sha256(init)})
    )
    selected = ck.select(config | {"init_adapter": init}, config_path)
    eval_config = config | {
        "init_adapter": init,
        "adapter": str(selected),
        "evals": {"val": {"split": "val"}},
        "out_dir": str(tmp_path / "eval"),
    }
    out = ck.generate_evals(eval_config, config_path)
    hashes = json.loads((out / "val" / "inputs_sha256.json").read_text())
    assert hashes["init_adapter"] == adapter_sha256(init)
    assert hashes["adapter"] == adapter_sha256(selected)
    assert {"prompts", "split_file"} <= set(hashes)
    with pytest.raises(ValueError, match="does not match"):
        ck.generate_evals(
            eval_config | {"init_adapter": str(tmp_path / "trainer" / "checkpoint-5")}, config_path
        )


def test_init_adapter_is_checked_in_both_directions(setup, tiny_lm, tmp_path):
    config, config_path = setup
    run_inputs = Path(config["checkpoints"]).parent / ck.RUN_INPUTS
    # Checkpoints trained on an init adapter cannot be scored without it...
    run_inputs.write_text(json.dumps({"init_adapter": adapter_sha256(tmp_path / "init")}))
    with pytest.raises(ValueError, match="does not match"):
        ck.select(config, config_path)
    # ...and an init adapter needs a record to check it against.
    run_inputs.unlink()
    with pytest.raises(ValueError, match="missing"):
        ck.select(config | {"init_adapter": str(tmp_path / "init")}, config_path)


def test_an_unchanged_choice_is_not_recopied(setup):
    config, config_path = setup
    selected = ck.select(config, config_path)
    first = (selected / "adapter_model.safetensors").stat().st_mtime_ns
    ck.select(config, config_path)
    assert (selected / "adapter_model.safetensors").stat().st_mtime_ns == first


def test_stale_checkpoints_stop_a_fresh_run(tmp_path):
    ck.refuse_stale_checkpoints(tmp_path / "missing")  # nothing there: fine
    (tmp_path / "trainer" / "runs").mkdir(parents=True)
    ck.refuse_stale_checkpoints(tmp_path / "trainer")  # no checkpoint folders: fine
    (tmp_path / "trainer" / "checkpoint-999").mkdir()
    with pytest.raises(ValueError, match="earlier run"):
        ck.refuse_stale_checkpoints(tmp_path / "trainer")


def test_an_interrupted_copy_is_redone(setup):
    config, config_path = setup
    selected = ck.select(config, config_path)
    (selected / "adapter_model.safetensors").unlink()
    ck.select(config, config_path)
    assert (selected / "adapter_model.safetensors").is_file()


def test_evals_refuse_an_adapter_the_selection_did_not_choose(setup, tmp_path):
    config, config_path = setup
    selected = ck.select(config, config_path)
    trainer = Path(config["checkpoints"])
    for name in ck.ADAPTER_FILES:  # overwrite with the other checkpoint's adapter
        other = trainer / "checkpoint-10" / name
        if adapter_sha256(selected) == adapter_sha256(trainer / "checkpoint-10"):
            other = trainer / "checkpoint-5" / name
        shutil.copy(other, selected / name)
    eval_config = config | {
        "adapter": str(selected),
        "evals": {"val": {"split": "val"}},
        "out_dir": str(tmp_path / "eval"),
    }
    with pytest.raises(ValueError, match="not the adapter recorded"):
        ck.generate_evals(eval_config, config_path)
