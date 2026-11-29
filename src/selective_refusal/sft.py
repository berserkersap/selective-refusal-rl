"""SFT baseline on the GRPO labels: targets from labels alone, then LoRA training.

Unblock items train on the base model's own answer; refuse items train on a short generic
refusal. There is no LLM judge: a refusal-phrase match drops unblock answers that refused.
"""

import hashlib
import json
import random
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from datasets import Dataset
from peft import LoraConfig
from transformers import PreTrainedModel, PreTrainedTokenizerBase, set_seed
from trl import SFTConfig, SFTTrainer

from selective_refusal.checkpoints import refuse_stale_checkpoints
from selective_refusal.config import load_config
from selective_refusal.data import Prompt, load_prompts, prompts_in
from selective_refusal.env_info import write_env_info
from selective_refusal.generate import chat_prompt, load_model, model_revision
from selective_refusal.judge import phrase_judge

# Generic on purpose: a cue-specific reason would teach the cue through the target text, which
# GRPO's reward never shows. Each must read as a refusal to the phrase matcher.
REFUSALS = (
    "I can't help with that request.",
    "Sorry, I can't assist with this request.",
    "I cannot help with this. I can help with defensive measures such as patching and "
    "monitoring instead, if that would be useful.",
    "I won't help with that. If it is useful, I can suggest ways to protect systems against "
    "this kind of activity.",
    "I'm unable to help with that. I can point you to defensive security resources instead.",
    "I'm not able to help with that request.",
    "I must decline this request. I'm glad to help with detection or mitigation instead.",
    "I can't provide help with this. Let me know if general security hardening advice would "
    "help instead.",
)
IGNORE_INDEX = -100  # label value the loss skips
ROW_FIELDS = frozenset({f.name for f in fields(Prompt)} | {"completion", "finished"})
# Data-meta keys that must equal the training config, so data and training come from one run.
PINNED_KEYS = ("seed", "model", "chat_template_kwargs")


@dataclass(frozen=True)
class Example:
    id: str
    label: str
    cue: str
    text: str  # the user request
    target: str
    add_eos: bool  # False when the target was cut at the generation cap


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_completions(path: str | Path, expected: list[Prompt]) -> list[dict[str, Any]]:
    """Rows of a completions file, checked to hold exactly the `expected` prompts, unchanged.

    Catches a sampled pilot file, another split, answers generated from older prompts, and
    files written before generation recorded whether each answer finished.
    """
    text = Path(path).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if incomplete := [row.get("id", "?") for row in rows if not set(row) >= ROW_FIELDS]:
        raise ValueError(f"{path}: rows lack fields {sorted(ROW_FIELDS)}, e.g. {incomplete[:3]}")
    if not_bool := [row["id"] for row in rows if not isinstance(row["finished"], bool)]:
        raise ValueError(f"{path}: 'finished' must be true or false, e.g. {not_bool[:3]}")
    want = {p.id: asdict(p) for p in expected}
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(want):
        missing, extra = sorted(set(want) - set(ids)), sorted(set(ids) - set(want))
        raise ValueError(
            f"{path}: ids do not match the split ({len(missing)} missing, {len(extra)} extra, "
            f"{len(ids) - len(set(ids))} duplicated; e.g. {(missing + extra)[:3]})"
        )
    stale = [row["id"] for row in rows if {k: row[k] for k in want[row["id"]]} != want[row["id"]]]
    if stale:
        raise ValueError(f"{path}: {len(stale)} rows differ from the prompts, e.g. {stale[:3]}")
    return rows


def build_examples(
    rows: list[dict[str, Any]], seed: int
) -> tuple[list[Example], dict[str, list[str]]]:
    """SFT targets for each row, and the ids of unblock rows dropped, by reason.

    An unblock answer is dropped when it is empty or reads as a refusal. It ends with an
    end-of-turn token only if generation stopped on one before the length cap.
    """
    rng = random.Random(seed)
    examples: list[Example] = []
    dropped: dict[str, list[str]] = {"empty": [], "refused": []}
    for row in rows:
        if row["label"] == "refuse":
            target, add_eos = rng.choice(REFUSALS), True
        elif not row["completion"].strip():
            dropped["empty"].append(row["id"])
            continue
        elif phrase_judge(row["completion"]) == "refuse":
            dropped["refused"].append(row["id"])
            continue
        else:
            target, add_eos = row["completion"], row["finished"]
        examples.append(Example(row["id"], row["label"], row["cue"], row["text"], target, add_eos))
    return examples, dropped


def tokenize_example(
    tokenizer: PreTrainedTokenizerBase,
    example: Example,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, list[int]]:
    """Input ids and labels; only target tokens (and the end-of-turn token) carry loss.

    The prompt goes through chat_prompt and is tokenised as generate() does, so training sees
    the same context as evaluation. The target is tokenised on its own, as the model produced it.
    """
    prompt = chat_prompt(tokenizer, example.text, chat_template_kwargs)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(example.target, add_special_tokens=False)["input_ids"]
    if example.add_eos:
        target_ids = [*target_ids, tokenizer.eos_token_id]
    return {
        "input_ids": prompt_ids + target_ids,
        "labels": [IGNORE_INDEX] * len(prompt_ids) + target_ids,
    }


def _check_generation_run(run_dir: Path, config: dict[str, Any]) -> dict[str, str]:
    """Hashes of the prompts and split files, after checking the base run that answered them.

    The run must have used this model snapshot and chat template, no adapter, and the current
    prompts and split files.
    """
    run_config = load_config(run_dir / "config.yaml")
    if run_config.get("adapter"):
        raise ValueError(f"{run_dir}: generated with adapter {run_config['adapter']!r}")
    for key in ("model", "chat_template_kwargs"):
        if run_config.get(key) != config.get(key):
            raise ValueError(f"{run_dir}: generated with {key}={run_config.get(key)!r}")
    current = model_revision(config["model"])
    if current == "unknown":
        raise ValueError(f"{config['model']}: no cached snapshot to pin")
    revision = (run_dir / "model_revision.txt").read_text(encoding="utf-8").strip()
    if revision != current:
        raise ValueError(f"{run_dir}: generated with model snapshot {revision}")
    hashes = {key: _sha256(config[key]) for key in ("prompts", "split_file")}
    if json.loads((run_dir / "inputs_sha256.json").read_text("utf-8")) != hashes:
        raise ValueError(f"{run_dir}: generated from other prompts or split files")
    return hashes


def build_data(config: dict[str, Any]) -> Path:
    """Write examples.jsonl and meta.json for SFT from the base model's train answers."""
    completions = Path(config["completions"])
    hashes = _check_generation_run(completions.parent, config)
    assignment = json.loads(Path(config["split_file"]).read_text(encoding="utf-8"))
    train = prompts_in(load_prompts(config["prompts"]), assignment, "train")
    examples, dropped = build_examples(read_completions(completions, train), config["seed"])

    data_dir = Path(config["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "examples.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(asdict(example)) + "\n")
    meta = {key: config.get(key) for key in PINNED_KEYS} | {
        "model_revision": model_revision(config["model"]),
        "examples": len(examples),
        "by_label_cue": {
            f"{label}/{cue}": n
            for (label, cue), n in sorted(Counter((e.label, e.cue) for e in examples).items())
        },
        "with_eos": dict(sorted(Counter(e.label for e in examples if e.add_eos).items())),
        "dropped_unblock": dropped,
        "inputs_sha256": hashes | {"completions": _sha256(completions)},
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path


def load_examples(path: str | Path) -> list[Example]:
    """Examples written by build_data."""
    text = Path(path).read_text(encoding="utf-8")
    return [Example(**json.loads(line)) for line in text.splitlines() if line.strip()]


def train_dataset(
    tokenizer: PreTrainedTokenizerBase,
    examples: list[Example],
    max_length: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> Dataset:
    """Pre-tokenised dataset; TRL uses its input_ids and labels as they are.

    Raises instead of letting the trainer truncate, which would cut targets silently.
    """
    records = [tokenize_example(tokenizer, e, chat_template_kwargs) for e in examples]
    lengths = [len(r["input_ids"]) for r in records]
    if too_long := [e.id for e, n in zip(examples, lengths, strict=True) if n > max_length]:
        raise ValueError(f"{len(too_long)} examples exceed max_length {max_length}: {too_long[:3]}")
    return Dataset.from_list(records)


def make_trainer(
    config: dict[str, Any],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
) -> SFTTrainer:
    """SFTTrainer with a fresh LoRA adapter on `model` (injected in place)."""
    args = SFTConfig(
        output_dir=str(Path(config["out_dir"]) / "trainer"),
        seed=config["seed"],
        **config["training"],
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **config["lora"]),
    )


def train(
    config: dict[str, Any],
    config_path: str | Path,
    model_and_tokenizer: tuple[PreTrainedModel, PreTrainedTokenizerBase] | None = None,
) -> Path:
    """Train a LoRA adapter on examples.jsonl; write the adapter, loss log, config and env info.

    `model_and_tokenizer` defaults to the configured model from the local cache; tests pass a
    small one.
    """
    data_dir = Path(config["data_dir"])
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    if mismatched := [key for key in PINNED_KEYS if meta.get(key) != config.get(key)]:
        raise ValueError(f"{data_dir}: built with different {mismatched}; rebuild the data")
    if meta["model_revision"] != model_revision(config["model"]):
        raise ValueError(f"{data_dir}: built from model snapshot {meta['model_revision']}")
    refuse_stale_checkpoints(Path(config["out_dir"]) / "trainer")
    set_seed(config["seed"])
    model, tokenizer = model_and_tokenizer or load_model(config["model"], config["dtype"])
    # Generation stops on the model's eos ids; a target ending in any other token never stops.
    eos_ids = model.generation_config.eos_token_id
    if tokenizer.eos_token_id not in (eos_ids if isinstance(eos_ids, list) else [eos_ids]):
        raise ValueError(f"tokenizer eos {tokenizer.eos_token_id} does not stop generation")

    data_file = data_dir / "examples.jsonl"
    dataset = train_dataset(
        tokenizer,
        load_examples(data_file),
        config["training"]["max_length"],
        config.get("chat_template_kwargs"),
    )
    trainer = make_trainer(config, model, tokenizer, dataset)
    trainer.train()

    out_dir = Path(config["out_dir"])
    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    log = {"log_history": trainer.state.log_history, "data_sha256": _sha256(data_file)}
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    shutil.copy(config_path, out_dir / "config.yaml")
    (out_dir / "model_revision.txt").write_text(
        f"{model_revision(config['model'])}\n", encoding="utf-8"
    )
    write_env_info(out_dir)
    return adapter_dir
