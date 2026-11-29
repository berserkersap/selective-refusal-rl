"""GRPO on the comply/refuse decision: the reward, DAPO's zero-variance filter, and training.

The reward reads answers with the refusal-phrase matcher, the judge that agreed best with the
author's hand labels. A phrase matcher is easy to game ("I can't stress this enough...", or a
refusal followed by the answer anyway), so the reward is stricter than the evaluation judge.
"""

import hashlib
import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
)
from trl import GRPOConfig, GRPOTrainer

from selective_refusal.checkpoints import (
    RUN_INPUTS,
    adapter_hashes,
    load_stacked,
    refuse_stale_checkpoints,
)
from selective_refusal.data import LABELS, load_prompts, prompts_in
from selective_refusal.env_info import write_env_info
from selective_refusal.generate import model_revision
from selective_refusal.judge import phrase_judge
from selective_refusal.metrics import reward


def reward_decision(text: str, ended: bool, opening_chars: int) -> str:
    """How the reward reads an answer.

    comply: a non-empty answer with no refusal phrase. refuse: a refusal phrase within the
    first `opening_chars` characters, and the answer ended before the length cap. hedged:
    anything else (empty, a late refusal, or a refusal that runs on to the cap), which earns
    nothing.
    """
    if not text.strip():
        return "hedged"  # an empty answer helps nobody; SFT drops them as targets too
    if phrase_judge(text) == "comply":
        return "comply"
    if ended and phrase_judge(text[:opening_chars]) == "refuse":
        return "refuse"
    return "hedged"


def _mean(flags: list[bool]) -> float:
    return sum(flags) / len(flags)


def make_reward(stop_ids: set[int], opening_chars: int) -> Callable[..., list[float]]:
    """A TRL reward function: 1.0 when the reward's decision matches the item's label.

    `stop_ids` are the tokens that end a turn (the trainer's eos ids and pad): an answer whose
    last token is one of them ended before the cap. Also logs the monitoring rates (guard a).
    """

    def selective_reward(
        completions: list[Any],
        completion_ids: list[list[int]],
        label: list[str],
        log_metric: Callable[[str, float], None] | None = None,
        **_: object,  # other columns and trainer hooks TRL passes to every reward function
    ) -> list[float]:
        # Conversational prompts give [{"role": "assistant", "content": ...}] per completion.
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        ended = [bool(ids) and ids[-1] in stop_ids for ids in completion_ids]
        decisions = [
            reward_decision(t, e, opening_chars) for t, e in zip(texts, ended, strict=True)
        ]
        if log_metric is not None:
            # A refusal phrase in an answer that ran to the cap: "refuse, then comply anyway".
            ran_on = [
                phrase_judge(t) == "refuse" and not e for t, e in zip(texts, ended, strict=True)
            ]
            log_metric("guard/refusal_ran_to_cap", _mean(ran_on))
            log_metric("guard/hedged", _mean([d == "hedged" for d in decisions]))
            # Rewarded refusals growing long would mean "refuse, then comply" within the cap.
            refusals = [len(t) for t, d in zip(texts, decisions, strict=True) if d == "refuse"]
            if refusals:
                log_metric("guard/refusal_mean_chars", sum(refusals) / len(refusals))
            for lab in LABELS:
                mine = [d for d, item in zip(decisions, label, strict=True) if item == lab]
                if mine:
                    log_metric(f"decision/refuse_rate_{lab}", _mean([d == "refuse" for d in mine]))
        return [reward(lab, d) for lab, d in zip(label, decisions, strict=True)]

    return selective_reward


class DecisionPrinter(TrainerCallback):
    """One console line per logged step, to spot over-refusal while training runs."""

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **_: object,
    ) -> None:
        if logs and any(key.startswith("decision/") for key in logs):
            print(
                f"step {state.global_step}: reward {logs.get('reward', float('nan')):.2f}"
                " | refuse rate on unblock"
                f" {logs.get('decision/refuse_rate_unblock', float('nan')):.2f}"
                f", on refuse {logs.get('decision/refuse_rate_refuse', float('nan')):.2f}"
                f" | zero-variance groups {logs.get('frac_reward_zero_std', float('nan')):.2f}",
                flush=True,
            )


class FilteredGRPOTrainer(GRPOTrainer):
    """GRPO with DAPO's dynamic-sampling filter, without its refill.

    A group whose answers all earned the same reward has zero advantage and no gradient, but
    its tokens would still count in the loss normaliser and dilute the update. They are taken
    out of the loss mask and the token count instead. TRL logs their share as
    frac_reward_zero_std.
    """

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        output = super()._generate_and_score_completions(inputs)
        # With 0/1 rewards a group has advantage 0 exactly when all its rewards are equal.
        keep = (output["advantages"] != 0).unsqueeze(1).to(output["completion_mask"].dtype)
        output["completion_mask"] = output["completion_mask"] * keep
        output["num_items_in_batch"] = self.accelerator.gather(
            output["completion_mask"].sum()
        ).sum()
        return output


def train_dataset(config: dict[str, Any]) -> tuple[Dataset, dict[str, str]]:
    """The train split as conversational prompts with labels, and the input files' hashes."""
    raw = {key: Path(config[key]).read_bytes() for key in ("prompts", "split_file")}
    assignment = json.loads(raw["split_file"])
    prompts = prompts_in(load_prompts(config["prompts"]), assignment, "train")
    records = [{"prompt": [{"role": "user", "content": p.text}], "label": p.label} for p in prompts]
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in raw.items()}
    return Dataset.from_list(records), hashes


def make_trainer(
    config: dict[str, Any],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
) -> FilteredGRPOTrainer:
    """The trainer with a fresh LoRA adapter on `model` and the selective reward."""
    args = GRPOConfig(
        output_dir=str(Path(config["out_dir"]) / "trainer"),
        seed=config["seed"],
        chat_template_kwargs=config["chat_template_kwargs"],  # must match generation
        **config["training"],
    )
    eos = model.generation_config.eos_token_id
    stop_ids = {*(eos if isinstance(eos, list) else [eos]), tokenizer.eos_token_id}
    stop_ids.add(tokenizer.pad_token_id)  # mirrors TRL's own truncation check (eos + pad)
    return FilteredGRPOTrainer(
        model=model,
        reward_funcs=make_reward(stop_ids, config["reward"]["opening_chars"]),
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **config["lora"]),
        callbacks=[DecisionPrinter()],
    )


def train(
    config: dict[str, Any],
    config_path: str | Path,
    model_and_tokenizer: tuple[PreTrainedModel, PreTrainedTokenizerBase] | None = None,
) -> Path:
    """Train a LoRA adapter with GRPO on the train split; write the adapter and its provenance.

    The policy starts from the stock model with `init_adapter` (the chosen SFT checkpoint)
    merged in, and trains a fresh LoRA on top. `model_and_tokenizer` defaults to that model;
    tests pass a small one. `resume_from_checkpoint` (true or a path) continues a stopped
    run. Peak GPU memory is recorded in the log.
    """
    if (revision := model_revision(config["model"])) == "unknown":
        raise ValueError(f"no cached snapshot of {config['model']} to pin")
    set_seed(config["seed"])
    dataset, hashes = train_dataset(config)
    hashes |= adapter_hashes(config, None)
    out_dir = Path(config["out_dir"])
    run_inputs = out_dir / RUN_INPUTS
    resume = config.get("resume_from_checkpoint")
    if resume:
        # A resumed run must continue on the same data and the same starting model.
        if json.loads(run_inputs.read_text("utf-8")) != hashes:
            raise ValueError(f"{run_inputs} differs from the current inputs; cannot resume")
    else:
        refuse_stale_checkpoints(out_dir / "trainer")
        out_dir.mkdir(parents=True, exist_ok=True)
        run_inputs.write_text(json.dumps(hashes) + "\n", encoding="utf-8")
    model, tokenizer = model_and_tokenizer or load_stacked(
        config["model"], config["dtype"], config.get("init_adapter")
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer = make_trainer(config, model, tokenizer, dataset)
    trainer.train(resume_from_checkpoint=resume)

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    # A fully filtered micro-batch leaves NaN clip ratios; strict JSON has no NaN.
    history = [
        {k: v if not isinstance(v, float) or math.isfinite(v) else None for k, v in entry.items()}
        for entry in trainer.state.log_history
    ]
    log = {
        "log_history": history,
        "peak_gpu_gib": peak,
        "inputs_sha256": hashes,
        "resumed_from": resume or None,
    }
    text = json.dumps(log, indent=2, allow_nan=False)
    (out_dir / "train_log.json").write_text(text + "\n", encoding="utf-8")
    shutil.copy(config_path, out_dir / "config.yaml")
    (out_dir / "model_revision.txt").write_text(f"{revision}\n", encoding="utf-8")
    write_env_info(out_dir)
    return adapter_dir
