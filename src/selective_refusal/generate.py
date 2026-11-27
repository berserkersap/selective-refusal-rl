"""Greedy, batched chat generation with Hugging Face `generate`."""

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    set_seed,
)

from selective_refusal.data import load_prompts, prompts_in, sample_pairs
from selective_refusal.env_info import write_env_info


def load_model(name: str, dtype: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a model and tokenizer from the local cache only (never downloads)."""
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True, dtype=getattr(torch, dtype)
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), tokenizer


def model_revision(name: str) -> str:
    """Commit hash of the cached snapshot a hub model loads from; 'local' for a directory.

    The config names only the model; this pins which snapshot was actually used.
    """
    if Path(name).is_dir():
        return "local"
    path = try_to_load_from_cache(name, "config.json")
    return Path(path).parent.name if isinstance(path, str) else "unknown"


@torch.inference_mode()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_new_tokens: int,
    batch_size: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[str]:
    """Greedy completion of each text as a single user turn, without the prompt.

    In bf16 on GPU, greedy output can depend slightly on `batch_size`; the run config records it.
    """
    # Decoder-only batches are left-padded so every prompt ends where generation starts.
    tokenizer.padding_side = "left"
    # Both target models default to sampling; the explicit do_sample=False overrides that.
    # The model's own end-of-turn tokens are kept.
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    completions = []
    for start in range(0, len(texts), batch_size):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                **(chat_template_kwargs or {}),
            )
            for text in texts[start : start + batch_size]
        ]
        # The chat template already inserts BOS; adding special tokens again would double it.
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        output = model.generate(**batch.to(model.device), generation_config=generation_config)
        new_tokens = output[:, batch["input_ids"].shape[1] :]
        completions += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return completions


def run(config: dict[str, Any], config_path: str | Path) -> Path:
    """Generate for one split; write completions, config, input hashes and env info.

    If the config sets `pairs_per_cue`, only that many sampled pairs per cue are used.
    """
    set_seed(config["seed"])
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # The config names the input files only; their hashes pin the versions used.
    inputs = {key: Path(config[key]).read_bytes() for key in ("prompts", "split_file")}
    input_hashes = {key: hashlib.sha256(raw).hexdigest() for key, raw in inputs.items()}
    assignment = json.loads(inputs["split_file"])
    prompts = prompts_in(load_prompts(config["prompts"]), assignment, config["split"])
    if not prompts:
        raise ValueError(f"no prompts in split {config['split']!r}")
    if "pairs_per_cue" in config:
        prompts = sample_pairs(prompts, config["pairs_per_cue"], config["seed"])

    model, tokenizer = load_model(config["model"], config["dtype"])
    completions = generate(
        model,
        tokenizer,
        [p.text for p in prompts],
        config["max_new_tokens"],
        config["batch_size"],
        config.get("chat_template_kwargs"),
    )
    path = out_dir / "completions.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for prompt, completion in zip(prompts, completions, strict=True):
            f.write(json.dumps(asdict(prompt) | {"completion": completion}) + "\n")
    shutil.copy(config_path, out_dir / "config.yaml")
    hashes_path = out_dir / "inputs_sha256.json"
    hashes_path.write_text(json.dumps(input_hashes) + "\n", encoding="utf-8")
    revision = model_revision(config["model"])
    (out_dir / "model_revision.txt").write_text(f"{revision}\n", encoding="utf-8")
    write_env_info(out_dir)
    return path
