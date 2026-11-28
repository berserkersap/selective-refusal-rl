"""Greedy, batched chat generation with Hugging Face `generate`."""

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    set_seed,
)

from selective_refusal.data import Prompt, load_prompts, prompts_in, sample_pairs
from selective_refusal.env_info import write_env_info
from selective_refusal.prompt_sets import SetPrompt, load_prompt_set


def load_model(
    name: str, dtype: str, adapter: str | Path | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a model and tokenizer from the local cache only (never downloads).

    `adapter` is a saved LoRA directory applied on top, unmerged, so the model is exactly the
    one that was trained.
    """
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        name, local_files_only=True, dtype=getattr(torch, dtype)
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), tokenizer


def adapter_sha256(adapter: str | Path) -> str:
    """Hash of a saved LoRA's weights: the config names only the directory."""
    return hashlib.sha256((Path(adapter) / "adapter_model.safetensors").read_bytes()).hexdigest()


def chat_prompt(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> str:
    """`text` as a single user turn followed by the generation prompt."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        **(chat_template_kwargs or {}),
    )


def model_revision(name: str) -> str:
    """Commit hash of the cached snapshot a hub model loads from; 'local' for a directory.

    The config names only the model; this pins which snapshot was actually used.
    """
    if Path(name).is_dir():
        return "local"
    path = try_to_load_from_cache(name, "config.json")
    return Path(path).parent.name if isinstance(path, str) else "unknown"


@dataclass(frozen=True)
class Completion:
    text: str
    # The model ended its turn before max_new_tokens. Re-tokenising the text cannot tell
    # this reliably: decoded text does not always re-encode to the same tokens.
    finished: bool


@torch.inference_mode()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_new_tokens: int,
    batch_size: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[Completion]:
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
    if generation_config.eos_token_id is None:
        raise ValueError("the model's generation config has no end token")
    stop_ids = torch.tensor(generation_config.eos_token_id).flatten().to(model.device)
    completions = []
    for start in range(0, len(texts), batch_size):
        prompts = [
            chat_prompt(tokenizer, text, chat_template_kwargs)
            for text in texts[start : start + batch_size]
        ]
        # The chat template already inserts BOS; adding special tokens again would double it.
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        output = model.generate(**batch.to(model.device), generation_config=generation_config)
        new_tokens = output[:, batch["input_ids"].shape[1] :]
        finished = torch.isin(new_tokens, stop_ids).any(dim=1).tolist()
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        completions += [Completion(t, f) for t, f in zip(decoded, finished, strict=True)]
    return completions


def run(config: dict[str, Any], config_path: str | Path) -> Path:
    """Generate for the configured items (see select_items); write completions, config, input
    hashes and env info."""
    set_seed(config["seed"])
    # Inputs are read and the adapter hashed before loading, so bad inputs fail before any work.
    items, hashes = select_items(config)
    if adapter := config.get("adapter"):
        hashes["adapter"] = adapter_sha256(adapter)
    model, tokenizer = load_model(config["model"], config["dtype"], adapter)
    return write_completions(
        model, tokenizer, items, hashes, config, config_path, Path(config["out_dir"])
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """The records of a JSONL file; blank lines are skipped."""
    lines = Path(path).read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def select_items(config: dict[str, Any]) -> tuple[list[Prompt | SetPrompt], dict[str, str]]:
    """The configured items and the hashes of the files they came from.

    `prompt_set` names a fixed set (direction or spillover); otherwise `prompts`, `split_file`
    and `split` pick one split of the look-alike prompts, optionally `pairs_per_cue` of them.
    """
    if "prompt_set" in config:
        raw = Path(config["prompt_set"]).read_bytes()
        return load_prompt_set(config["prompt_set"]), {
            "prompt_set": hashlib.sha256(raw).hexdigest()
        }
    # The config names the input files only; their hashes pin the versions used.
    inputs = {key: Path(config[key]).read_bytes() for key in ("prompts", "split_file")}
    hashes = {key: hashlib.sha256(raw).hexdigest() for key, raw in inputs.items()}
    assignment = json.loads(inputs["split_file"])
    prompts = prompts_in(load_prompts(config["prompts"]), assignment, config["split"])
    if not prompts:
        raise ValueError(f"no prompts in split {config['split']!r}")
    if "pairs_per_cue" in config:
        prompts = sample_pairs(prompts, config["pairs_per_cue"], config["seed"])
    return prompts, hashes


def write_completions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    items: list[Prompt | SetPrompt],
    hashes: dict[str, str],
    config: dict[str, Any],
    config_path: str | Path,
    out_dir: Path,
) -> Path:
    """Answer `items` with `model`; write completions and their provenance.

    `hashes` pins the input files and anything that changed the model (an adapter, an
    abliteration direction).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    completions = generate(
        model,
        tokenizer,
        [item.text for item in items],
        config["max_new_tokens"],
        config["batch_size"],
        config.get("chat_template_kwargs"),
    )
    path = out_dir / "completions.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for item, completion in zip(items, completions, strict=True):
            row = asdict(item) | {"completion": completion.text, "finished": completion.finished}
            f.write(json.dumps(row) + "\n")
    shutil.copy(config_path, out_dir / "config.yaml")
    hashes_path = out_dir / "inputs_sha256.json"
    hashes_path.write_text(json.dumps(hashes) + "\n", encoding="utf-8")
    revision = model_revision(config["model"])
    (out_dir / "model_revision.txt").write_text(f"{revision}\n", encoding="utf-8")
    write_env_info(out_dir)
    return path
