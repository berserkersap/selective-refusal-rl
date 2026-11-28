"""Residual-stream activations at the last prompt token, after every decoder layer."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase, set_seed

from selective_refusal.env_info import write_env_info
from selective_refusal.generate import adapter_sha256, chat_prompt, load_model, model_revision


def decoder_layers(model: PreTrainedModel) -> nn.ModuleList:
    """The decoder blocks of a causal LM, with or without a LoRA adapter on top."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    return base.model.layers


@torch.inference_mode()
def last_token_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    batch_size: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Each layer's output at the last prompt token: float32, shape (texts, layers, hidden).

    The last token closes the generation prompt, where the model commits to how its answer
    starts. Prompts are left-padded with positions counted over real tokens, as in judge().
    """
    tokenizer.padding_side = "left"
    captured: list[torch.Tensor] = []

    def keep_last(
        _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor | tuple
    ) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[:, -1].float().cpu())

    handles = [layer.register_forward_hook(keep_last) for layer in decoder_layers(model)]
    batches = []
    try:
        for start in range(0, len(texts), batch_size):
            prompts = [
                chat_prompt(tokenizer, text, chat_template_kwargs)
                for text in texts[start : start + batch_size]
            ]
            # The chat template already inserts BOS; adding special tokens again would double it.
            batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            position_ids = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            captured.clear()
            model(
                **batch.to(model.device),
                position_ids=position_ids.to(model.device),
                logits_to_keep=1,
            )
            batches.append(torch.stack(captured, dim=1))
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(batches)


def read_texts(raw: bytes) -> tuple[list[str], list[str]]:
    """Ids and texts of a JSONL prompt file's bytes. Labels are joined later by id, from the
    validating loaders, so extraction never sees them."""
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
    return [r["id"] for r in rows], [r["text"] for r in rows]


def load_activations(acts_dir: Path, name: str, source: Path, ids: list[str]) -> np.ndarray:
    """Activations of the `ids` items of `source`, in that order, checked against its hash.

    `ids` may be any subset of the saved items (e.g. one label class).
    """
    meta = json.loads((acts_dir / "meta.json").read_text("utf-8"))
    if meta["inputs_sha256"][name] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError(f"{acts_dir}: {name} activations are from another version of {source}")
    saved = torch.load(acts_dir / f"{name}.pt", weights_only=True)
    index = {item_id: row for row, item_id in enumerate(saved["ids"])}
    if missing := set(ids) - set(index):
        raise ValueError(f"{acts_dir / name}.pt lacks ids from {source}: {sorted(missing)[:5]}")
    return saved["acts"].numpy()[[index[i] for i in ids]]


def run(config: dict[str, Any], config_path: str | Path) -> Path:
    """Write <source>.pt ({"ids", "acts"}) for each configured prompt file, plus meta."""
    set_seed(config["seed"])
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model_revision": model_revision(config["model"])}
    # Hashed before the forward passes, so a missing adapter fails before any work.
    if adapter := config.get("adapter"):
        meta["adapter_sha256"] = adapter_sha256(adapter)
    model, tokenizer = load_model(config["model"], config["dtype"], adapter)
    hashes = {}
    for name, path in config["sources"].items():
        raw = Path(path).read_bytes()  # hashed and parsed from the same bytes
        hashes[name] = hashlib.sha256(raw).hexdigest()
        ids, texts = read_texts(raw)
        acts = last_token_activations(
            model, tokenizer, texts, config["batch_size"], config.get("chat_template_kwargs")
        )
        torch.save({"ids": ids, "acts": acts}, out_dir / f"{name}.pt")
    meta["inputs_sha256"] = hashes
    (out_dir / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    shutil.copy(config_path, out_dir / "config.yaml")
    write_env_info(out_dir)
    return out_dir
