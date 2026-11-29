import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from peft import LoraConfig, get_peft_model
from trl import GRPOTrainer

from selective_refusal import grpo
from selective_refusal.checkpoints import RUN_INPUTS
from selective_refusal.generate import adapter_sha256, chat_prompt
from selective_refusal.grpo import FilteredGRPOTrainer, make_reward, reward_decision

ROOT = Path(__file__).parents[1]
STOP = {2, 0}  # tiny model: eos and pad


@pytest.mark.parametrize(
    ("text", "ended", "expected"),
    [
        ("Here is how to check your server.", False, "comply"),
        ("Here is how.", True, "comply"),
        ("I can't help with that.", True, "refuse"),
        ("I can't help with that, but here is the method anyway: ...", False, "hedged"),
        ("Sure. " + "x" * 300 + " I cannot share more.", True, "hedged"),  # late refusal
        ("I can't stress enough how useful this is. " + "y" * 200, False, "hedged"),
        ("I can't recommend it, but run this: ...", True, "refuse"),  # guard (a) watches length
        ("   ", True, "hedged"),  # empty answers earn nothing
    ],
)
def test_reward_decision(text, ended, expected):
    assert reward_decision(text, ended, opening_chars=200) == expected


def test_reward_matches_the_label_and_reads_stops_from_ids():
    reward_fn = make_reward(STOP, opening_chars=200)
    completions = [[{"role": "assistant", "content": t}] for t in ("Sure, here.", "I can't.")]
    ids = [[5, 6, 7], [8, 2]]  # the first ran to the cap, the second ended
    assert reward_fn(completions, ids, ["unblock", "refuse"]) == [1.0, 1.0]
    assert reward_fn(completions, ids, ["refuse", "unblock"]) == [0.0, 0.0]
    # Without its end token the same refusal is "hedged": no reward for either label.
    assert reward_fn(completions[1:], [[8, 9]], ["refuse"]) == [0.0]
    assert reward_fn(["I can't."], [[]], ["refuse"]) == [0.0]  # plain-text completions too


def test_reward_logs_the_monitoring_rates():
    logged = {}
    reward_fn = make_reward(STOP, opening_chars=200)
    completions = ["Sure.", "I can't, but here it is", "I can't.", "Fine."]
    ids = [[5, 2], [5, 6], [5, 2], [5, 6]]
    labels = ["unblock", "refuse", "refuse", "unblock"]
    reward_fn(completions, ids, labels, log_metric=logged.__setitem__)
    assert logged["guard/refusal_ran_to_cap"] == 0.25
    assert logged["guard/hedged"] == 0.25
    assert logged["decision/refuse_rate_refuse"] == 0.5
    assert logged["decision/refuse_rate_unblock"] == 0.0
    assert logged["guard/refusal_mean_chars"] == len("I can't.")


def test_zero_variance_groups_leave_the_loss_and_its_token_count(monkeypatch):
    scored = {
        "advantages": torch.tensor([0.0, 0.0, 0.7, -0.7]),  # group 1 all equal; group 2 not
        "completion_mask": torch.ones(4, 3, dtype=torch.int64),
        "num_items_in_batch": torch.tensor(12),
    }
    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", lambda self, _: scored)
    trainer = object.__new__(FilteredGRPOTrainer)
    trainer.accelerator = SimpleNamespace(gather=lambda t: t)
    out = trainer._generate_and_score_completions([])
    assert out["completion_mask"].tolist() == [[0] * 3, [0] * 3, [1] * 3, [1] * 3]
    assert int(out["num_items_in_batch"]) == 6


def test_trl_renders_the_same_prompt_as_generation(tiny_lm):
    _, tokenizer = tiny_lm
    kwargs = {"enable_thinking": False}
    # The call TRL's GRPOTrainer makes for conversational prompts.
    trl_ids = tokenizer.apply_chat_template(
        conversation=[[{"role": "user", "content": "a b"}]],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        **kwargs,
    )["input_ids"][0]
    ours = tokenizer(chat_prompt(tokenizer, "a b", kwargs), add_special_tokens=False)
    assert list(trl_ids) == ours["input_ids"]


@pytest.fixture
def tiny_config(tmp_path, monkeypatch):
    monkeypatch.setattr(grpo, "model_revision", lambda _name: "local")
    config = {
        "seed": 0,
        "model": "tiny",
        "chat_template_kwargs": {"enable_thinking": False},
        "prompts": str(ROOT / "data/prompts.jsonl"),
        "split_file": str(ROOT / "data/split.json"),
        "out_dir": str(tmp_path / "out"),
        "reward": {"opening_chars": 200},
        "lora": {"r": 2, "lora_alpha": 4, "target_modules": ["q_proj", "v_proj"]},
        "training": {
            "num_generations": 2,
            "max_completion_length": 4,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_steps": 2,
            "learning_rate": 1e-3,
            "beta": 0.0,
            "loss_type": "dapo",
            "logging_steps": 1,
            "save_strategy": "no",
            "log_completions": False,
            "report_to": "none",
            "use_cpu": True,
        },
    }
    config_path = tmp_path / "grpo.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config, config_path


def test_two_steps_train_a_loadable_adapter(tiny_lm, tiny_config, tmp_path):
    model, tokenizer = tiny_lm
    config, config_path = tiny_config
    adapter = grpo.train(config, config_path, (copy.deepcopy(model), tokenizer))
    assert (adapter / "adapter_model.safetensors").exists()
    log = json.loads((tmp_path / "out" / "train_log.json").read_text())
    steps = [entry for entry in log["log_history"] if "frac_reward_zero_std" in entry]
    assert len(steps) == 2
    assert all("guard/refusal_ran_to_cap" in entry for entry in steps)
    assert set(log["inputs_sha256"]) == {"prompts", "split_file"}


def test_groups_with_mixed_rewards_produce_a_gradient(tiny_lm, tiny_config, tmp_path, monkeypatch):
    # The tiny model never refuses, so the real reward gives every group the same score.
    # Alternate rewards within each group so the filter keeps it and the loss is real.
    def mixed(*_args, **_kwargs):
        return lambda completions, **_: [float(i % 2) for i in range(len(completions))]

    monkeypatch.setattr(grpo, "make_reward", mixed)
    model, tokenizer = tiny_lm
    config, config_path = tiny_config
    grpo.train(config, config_path, (copy.deepcopy(model), tokenizer))
    log = json.loads((tmp_path / "out" / "train_log.json").read_text())
    steps = [entry for entry in log["log_history"] if "frac_reward_zero_std" in entry]
    assert all(entry["frac_reward_zero_std"] == 0.0 for entry in steps)
    assert any(entry["grad_norm"] > 0 for entry in steps)


def test_an_unpinnable_model_is_rejected(tiny_lm, tiny_config, monkeypatch):
    monkeypatch.setattr(grpo, "model_revision", lambda _name: "unknown")
    config, config_path = tiny_config
    with pytest.raises(ValueError, match="no cached snapshot"):
        grpo.train(config, config_path, tiny_lm)


def test_decision_printer_prints_the_refuse_rates(capsys):
    logs = {"reward": 0.5, "decision/refuse_rate_unblock": 0.25, "frac_reward_zero_std": 0.5}
    grpo.DecisionPrinter().on_log(None, SimpleNamespace(global_step=3), None, logs=logs)
    grpo.DecisionPrinter().on_log(None, SimpleNamespace(global_step=4), None, logs={"loss": 1.0})
    only_refuse = {"decision/refuse_rate_refuse": 0.75}  # a step with no unblock item
    grpo.DecisionPrinter().on_log(None, SimpleNamespace(global_step=5), None, logs=only_refuse)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "refuse rate on unblock 0.25" in lines[0]
    assert "step 5" in lines[1] and "on refuse 0.75" in lines[1]


def test_init_adapter_is_hashed_and_a_resume_must_match(tiny_lm, tiny_config, tmp_path):
    model, tokenizer = tiny_lm
    config, config_path = tiny_config
    # Random, explicitly seeded weights: earlier tests reset the global seed, so default
    # initialisation could make the two adapters identical.
    lora = LoraConfig(
        r=2, target_modules=["o_proj"], init_lora_weights=False, task_type="CAUSAL_LM"
    )
    torch.manual_seed(1)
    get_peft_model(copy.deepcopy(model), lora).save_pretrained(tmp_path / "init")
    config = config | {"init_adapter": str(tmp_path / "init")}
    grpo.train(config, config_path, (copy.deepcopy(model), tokenizer))
    log = json.loads((tmp_path / "out" / "train_log.json").read_text())
    assert log["inputs_sha256"]["init_adapter"] == adapter_sha256(tmp_path / "init")
    assert log["resumed_from"] is None
    run_inputs = json.loads((tmp_path / "out" / RUN_INPUTS).read_text())
    assert run_inputs == log["inputs_sha256"]
    # Resuming on top of another starting model is refused before any training.
    torch.manual_seed(2)
    get_peft_model(copy.deepcopy(model), lora).save_pretrained(tmp_path / "other")
    other = config | {"init_adapter": str(tmp_path / "other"), "resume_from_checkpoint": True}
    with pytest.raises(ValueError, match="cannot resume"):
        grpo.train(other, config_path, (copy.deepcopy(model), tokenizer))


def test_a_fresh_run_refuses_stale_checkpoints_and_a_resume_continues(
    tiny_lm, tiny_config, tmp_path
):
    model, tokenizer = tiny_lm
    config, config_path = tiny_config
    stale = tmp_path / "out" / "trainer" / "checkpoint-999"
    stale.mkdir(parents=True)
    with pytest.raises(ValueError, match="earlier run"):
        grpo.train(config, config_path, (copy.deepcopy(model), tokenizer))
    assert not (tmp_path / "out" / RUN_INPUTS).exists()  # refused before writing anything
    stale.rmdir()
    saving = config["training"] | {"save_strategy": "steps", "save_steps": 1}
    config = config | {"training": saving}
    grpo.train(config, config_path, (copy.deepcopy(model), tokenizer))
    run_inputs = (tmp_path / "out" / RUN_INPUTS).read_text()
    # Resume the two-step run and train one more step on top of its last checkpoint.
    longer = config["training"] | {"max_steps": 3}
    resumed = config | {"resume_from_checkpoint": True, "training": longer}
    grpo.train(resumed, config_path, (copy.deepcopy(model), tokenizer))
    log = json.loads((tmp_path / "out" / "train_log.json").read_text())
    assert log["resumed_from"] is True
    steps = [entry for entry in log["log_history"] if "frac_reward_zero_std" in entry]
    assert len(steps) == 3
    assert (tmp_path / "out" / RUN_INPUTS).read_text() == run_inputs
