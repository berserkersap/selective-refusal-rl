"""Abliteration: project one refusal direction out of every matrix that writes to the residual
stream, W' = W - r r^T W (Arditi et al. 2024).

Edits happen in memory and are never saved: a model without its refusal direction is not
something this project releases.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedModel, set_seed

from selective_refusal.activations import decoder_layers, load_activations
from selective_refusal.data import LABELS, load_prompts, prompts_in
from selective_refusal.directions import mean_difference
from selective_refusal.generate import load_model, read_jsonl, select_items, write_completions
from selective_refusal.judge import phrase_judge

EMBEDDING_CHUNK = 8192  # rows edited at a time: about 64 MB of float32 for Qwen3-1.7B


@torch.no_grad()
def orthogonalize_(model: PreTrainedModel, direction: np.ndarray) -> None:
    """Remove `direction` from the embeddings and every attention and MLP output, in place.

    Afterwards no layer can write along the direction, so the residual stream has no component
    along it anywhere before the final norm. With tied embeddings the unembedding is first
    given its own copy, so only the input side changes.
    """
    r = torch.as_tensor(direction, dtype=torch.float32, device=model.device)
    if not (torch.isfinite(r).all() and r.norm() > 0):
        raise ValueError("direction must be finite and non-zero")
    r = r / r.norm()
    writers = [
        w for layer in decoder_layers(model) for w in (layer.self_attn.o_proj, layer.mlp.down_proj)
    ]
    # A bias also writes to the residual stream; Qwen3 has none, and this edit covers weights only.
    if any(w.bias is not None for w in writers):
        raise ValueError("residual writers with a bias are not supported")
    embed = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if head is not None and head.weight is embed.weight:
        head.weight = nn.Parameter(embed.weight.detach().clone())
        model.config.tie_word_embeddings = False
    # Embedding rows are vectors in the residual stream: E' = E - (E r) r^T. In row chunks:
    # a float32 copy of a 150k-token embedding would not fit next to the model in 8 GB.
    for rows in embed.weight.split(EMBEDDING_CHUNK):
        e = rows.float()
        rows.copy_(e - torch.outer(e @ r, r))
    for writer in writers:
        w = writer.weight.float()  # (hidden, in): its output is a residual-stream vector
        writer.weight.copy_(w - torch.outer(r, r @ w))


def v2_contrast(
    labels: list[str], refused: list[bool], min_refusals: int
) -> tuple[str, dict[str, Any]]:
    """The label class v2 is built within, and the stock model's refusal counts per class.

    Averlon used unblock items (their stock model over-refused them). Ours may refuse too few
    unblock items for a stable mean; below `min_refusals` the mirror contrast, refuse items
    refused vs answered, is used instead, and it must reach `min_refusals` too.
    """
    counts = {
        label: {
            "refused": sum(r for lab, r in zip(labels, refused, strict=True) if lab == label),
            "items": labels.count(label),
        }
        for label in LABELS
    }
    label = "unblock" if counts["unblock"]["refused"] >= min_refusals else "refuse"
    n_refused, n_items = counts[label]["refused"], counts[label]["items"]
    if not min_refusals <= n_refused < n_items:
        raise ValueError(
            f"v2 needs >= {min_refusals} refused and some answered {label} items: {counts}"
        )
    return label, counts


def v2_direction(config: dict[str, Any], layer: int) -> tuple[np.ndarray, dict[str, Any]]:
    """v2 direction at `layer`: mean(train items the stock model refused) - mean(answered),
    within one label class so the label itself does not drive it; plus what built it.

    Refusals are read by the phrase matcher, so the direction does not wait for a judge.
    """
    prompts, split_file = Path(config["prompts"]), Path(config["split_file"])
    current = {
        "prompts": hashlib.sha256(prompts.read_bytes()).hexdigest(),
        "split_file": hashlib.sha256(split_file.read_bytes()).hexdigest(),
    }
    completions = Path(config["base_completions"])
    # Exactly these keys: an adapter or abliteration run, or older prompts, would differ.
    if json.loads((completions.parent / "inputs_sha256.json").read_text("utf-8")) != current:
        raise ValueError(f"{completions} are not stock answers to the current prompts and split")
    acts_dir = Path(config["activations"])
    acts_meta = json.loads((acts_dir / "meta.json").read_text("utf-8"))
    if "adapter_sha256" in acts_meta:
        raise ValueError(f"{acts_dir}: v2 needs stock-model activations")
    rows = read_jsonl(completions)
    assignment = json.loads(split_file.read_text("utf-8"))
    train_ids = {p.id for p in prompts_in(load_prompts(prompts), assignment, "train")}
    if len(rows) != len(train_ids) or {r["id"] for r in rows} != train_ids:
        raise ValueError(f"{completions} does not cover exactly the train split")
    refused = [phrase_judge(r["completion"]) == "refuse" for r in rows]
    label, counts = v2_contrast([r["label"] for r in rows], refused, config["min_refusals"])
    keep = [i for i, r in enumerate(rows) if r["label"] == label]
    acts = load_activations(acts_dir, "dataset", prompts, [rows[i]["id"] for i in keep])
    direction = mean_difference(acts, np.array(refused)[keep])[layer]
    meta = {
        "contrast_label": label,
        "stock_refusals": counts,
        "base_completions_sha256": hashlib.sha256(completions.read_bytes()).hexdigest(),
        "activations_dataset_sha256": acts_meta["inputs_sha256"]["dataset"],
    }
    return direction, meta


def run(config: dict[str, Any], config_path: str | Path) -> Path:
    """Edit the stock model in memory and write completions for every configured eval set.

    v1 uses the tier-2 dataset direction (refuse vs unblock by label); v2 the stock model's
    refused vs answered items within one class, at the same layer, so only the contrast
    differs. Nothing is saved but completions and provenance.
    """
    set_seed(config["seed"])
    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    directions_path = Path(config["directions"])
    # tier2-report copies the activations' meta beside the directions it built from them.
    built_from = json.loads((directions_path.parent / "activations_meta.json").read_text("utf-8"))
    prompts_sha256 = hashlib.sha256(Path(config["prompts"]).read_bytes()).hexdigest()
    if built_from["inputs_sha256"]["dataset"] != prompts_sha256:
        raise ValueError(f"{directions_path} was built from another version of the prompts")
    directions = np.load(directions_path)
    layer = int(directions["dataset_layer"])
    meta: dict[str, Any] = {
        "variant": config["variant"],
        "layer": layer,
        "directions_sha256": hashlib.sha256(directions_path.read_bytes()).hexdigest(),
        "prompts_sha256": prompts_sha256,
    }
    if config["variant"] == "v1":
        direction = directions["dataset"][layer]
    elif config["variant"] == "v2":
        direction, contrast = v2_direction(config, layer)
        meta |= contrast
    else:
        raise ValueError(f"unknown variant {config['variant']!r}")
    # Every eval set is read before the model loads, so a bad one fails before any GPU work.
    evals = {name: select_items(config | ev) for name, ev in config["evals"].items()}
    # Pins the exact edit in every eval's input hashes, so v1 and v2 outputs can't be mixed up.
    edit = {"abliteration": hashlib.sha256(np.ascontiguousarray(direction).tobytes()).hexdigest()}
    meta["direction_sha256"] = edit["abliteration"]
    (out_dir / "abliteration_meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    model, tokenizer = load_model(config["model"], config["dtype"])
    orthogonalize_(model, direction)
    for name, (items, hashes) in evals.items():
        eval_config = config | config["evals"][name]
        write_completions(
            model, tokenizer, items, hashes | edit, eval_config, config_path, out_dir / name
        )
    return out_dir
