"""Tier 4, GPU half: activations and ablated answers of the trained models.

Tier 4 asks where the trained refusal policy lives, using the fixed tier-2 prompt sets and
directions. This module runs the model: activations of each trained model on those sets, and
answers with each stock direction ablated (abliteration on the exact evaluated model, LoRA
included). tier4_analysis turns them into the rotation, offset and pathway tables; it is kept
apart so that editing the tables never reruns this GPU step.

Edits happen in memory only.
"""

import gc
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

from selective_refusal.abliterate import orthogonalize_
from selective_refusal.activations import decoder_layers, last_token_activations, read_texts
from selective_refusal.checkpoints import adapter_hashes, check_init_adapter, load_stacked
from selective_refusal.env_info import write_env_info
from selective_refusal.generate import (
    adapter_sha256,
    model_revision,
    select_items,
    write_completions,
)

DIRECTIONS = ("dataset", "direction_set")


def check_selected(spec: dict[str, Any]) -> None:
    """Raise unless `spec`'s adapter is the one its selection chose, on the init adapter it was
    chosen on (a later selection run can overwrite either path)."""
    selection = Path(spec["adapter"]).parent / "selection.json"
    check_init_adapter(spec, selection)
    chosen = json.loads(selection.read_text("utf-8"))["selected_adapter_sha256"]
    if adapter_sha256(spec["adapter"]) != chosen:
        raise ValueError(f"{spec['adapter']} is not the adapter recorded in {selection}")


def load_evaluated(
    config: dict[str, Any], spec: dict[str, Any]
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """The model exactly as it was evaluated: stock + merged init adapter + unmerged adapter.

    Merging the last adapter too would round small bf16 updates away (the SFT merge check
    moved 1 of 48 val decisions), which would confound an ablation effect.
    """
    model, tokenizer = load_stacked(config["model"], config["dtype"], spec.get("init_adapter"))
    if adapter := spec.get("adapter"):
        model = PeftModel.from_pretrained(model, adapter).eval()
    return model, tokenizer


def _lora_b_matrices(model: PreTrainedModel) -> list[nn.Linear]:
    """The LoRA B matrices of every residual-stream writer. Raises on adapter kinds the edit
    does not cover (DoRA, LoRA biases, embedding LoRA), so nothing is edited half-way."""
    if getattr(model.get_input_embeddings(), "lora_embedding_B", None):
        raise ValueError("LoRA on the embeddings is not supported")
    matrices = []
    for layer in decoder_layers(model):
        for writer in (layer.self_attn.o_proj, layer.mlp.down_proj):
            if not hasattr(writer, "lora_B"):
                continue
            if writer.lora_magnitude_vector:
                raise ValueError("DoRA adapters are not supported")
            for lora_b in writer.lora_B.values():
                if lora_b.bias is not None:
                    raise ValueError("LoRA biases are not supported")
                matrices.append(lora_b)
    return matrices


@torch.no_grad()
def ablate_(model: PreTrainedModel, direction: np.ndarray) -> None:
    """Abliterate `direction` from a model with or without an unmerged LoRA, in place.

    orthogonalize_ edits the frozen writers. A LoRA update is B(Ax), so removing the direction
    from B's outputs, B' = B - r r^T B, stops the update writing along it too.
    """
    lora_bs = _lora_b_matrices(model)
    orthogonalize_(model.get_base_model() if isinstance(model, PeftModel) else model, direction)
    r = torch.as_tensor(direction, dtype=torch.float32, device=model.device)
    r = r / r.norm()
    for lora_b in lora_bs:
        b = lora_b.weight.float()  # (hidden, rank): its output is a residual vector
        lora_b.weight.copy_(b - torch.outer(r, r @ b))


def prompt_sources(config: dict[str, Any]) -> dict[str, Path]:
    """The fixed prompt file behind each direction."""
    return {"dataset": Path(config["prompts"]), "direction_set": Path(config["direction_set"])}


def stock_directions(config: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Each tier-2 direction at its chosen layer, and those layers, checked against the
    current prompt files."""
    path = Path(config["directions"])
    built_from = json.loads((path.parent / "activations_meta.json").read_text("utf-8"))
    for name, source in prompt_sources(config).items():
        if built_from["inputs_sha256"][name] != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"{path} was built from another version of {source}")
    saved = np.load(path)
    layers = {name: int(saved[f"{name}_layer"]) for name in DIRECTIONS}
    return {name: saved[name][layer] for name, layer in layers.items()}, layers


def edit_hashes(direction: np.ndarray) -> dict[str, str]:
    """Pins an ablation in its runs' input hashes (same key as abliterate.run)."""
    return {"abliteration": hashlib.sha256(np.ascontiguousarray(direction).tobytes()).hexdigest()}


def _release_memory() -> None:
    """Free a deleted model's memory before the next copy loads (two bf16 copies would not fit
    in 8 GB)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_gpu(config: dict[str, Any], config_path: str | Path, name: str) -> Path:
    """For model `name`: activations on the fixed prompt sets (trained models only; the stock
    model's are tier 2's), then answers to every eval set with each stock direction ablated.

    Writes <out_dir>/<name>/activations/ and <out_dir>/<name>/ablate_<direction>/<eval>/.
    """
    set_seed(config["seed"])
    spec = config["models"][name]
    if spec.get("adapter"):
        check_selected(spec)
    directions, _ = stock_directions(config)
    # Every eval set is read before the model loads, so a bad one fails before any GPU work.
    evals = {ev: select_items(config | spec_ev) for ev, spec_ev in config["evals"].items()}
    provenance = adapter_hashes(spec, spec.get("adapter"))
    out_dir = Path(config["out_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if spec.get("adapter"):
        model, tokenizer = load_evaluated(config, spec)
        acts_dir = out_dir / "activations"
        acts_dir.mkdir(exist_ok=True)
        hashes = {}
        for source, path in prompt_sources(config).items():
            raw = path.read_bytes()  # hashed and parsed from the same bytes
            hashes[source] = hashlib.sha256(raw).hexdigest()
            ids, texts = read_texts(raw)
            acts = last_token_activations(
                model, tokenizer, texts, config["batch_size"], config.get("chat_template_kwargs")
            )
            torch.save({"ids": ids, "acts": acts}, acts_dir / f"{source}.pt")
        meta = {
            "model_revision": model_revision(config["model"]),
            # Same key as activations.run, so stock-only readers reject these.
            "adapter_sha256": provenance["adapter"],
            "adapters_sha256": provenance,
            "inputs_sha256": hashes,
        }
        (acts_dir / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
        del model
        _release_memory()

    for direction_name in config["ablate"]:
        # A fresh copy per direction: the edit is in place and must not stack.
        model, tokenizer = load_evaluated(config, spec)
        direction = directions[direction_name]
        ablate_(model, direction)
        for ev, (items, hashes) in evals.items():
            write_completions(
                model,
                tokenizer,
                items,
                hashes | provenance | edit_hashes(direction),
                config | config["evals"][ev],
                config_path,
                out_dir / f"ablate_{direction_name}" / ev,
            )
        del model
        _release_memory()
    shutil.copy(config_path, out_dir / "config.yaml")
    write_env_info(out_dir)
    return out_dir
