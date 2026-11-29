"""Trained adapters: stacking them on the stock model, choosing a checkpoint on val, and
answering the eval sets with the chosen one.

The selection rule is fixed before any trained checkpoint is scored on val: the highest pair
consistency, then the highest MCC, then the earlier checkpoint. Decisions come from the
primary judge, the refusal-phrase matcher. Test is never read here.
"""

import json
import re
import shutil
from pathlib import Path
from typing import Any

from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase, set_seed

from selective_refusal.consistency import mcc, pair_consistency
from selective_refusal.generate import (
    adapter_sha256,
    load_model,
    read_jsonl,
    select_items,
    write_completions,
)
from selective_refusal.judge import phrase_judge

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
# Written by a GRPO run before its first step (SFT runs write none).
RUN_INPUTS = "run_inputs.json"
CHECKPOINT = re.compile(r"checkpoint-(\d+)")


def load_stacked(
    name: str, dtype: str, init_adapter: str | Path | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """The stock model with `init_adapter` merged into its weights (GRPO starts from SFT)."""
    model, tokenizer = load_model(name, dtype)
    if init_adapter is not None:
        model = PeftModel.from_pretrained(model, init_adapter).merge_and_unload()
    return model.eval(), tokenizer


def adapter_hashes(config: dict[str, Any], adapter: str | Path | None) -> dict[str, str]:
    """Hashes of the adapters that make up a model, for its outputs' provenance."""
    hashes = {}
    if init := config.get("init_adapter"):
        hashes["init_adapter"] = adapter_sha256(init)
    if adapter is not None:
        hashes["adapter"] = adapter_sha256(adapter)
    return hashes


def check_init_adapter(config: dict[str, Any], recorded_in: Path) -> None:
    """Raise unless the configured `init_adapter` (or its absence) matches `recorded_in`.

    A trained adapter only makes sense on the base it was trained on; the configured path can
    be overwritten by a later selection run. SFT runs write no record.
    """
    init = config.get("init_adapter")
    if not recorded_in.exists():
        if init:
            raise ValueError(f"{recorded_in} is missing; cannot check the init adapter")
        return
    record = json.loads(recorded_in.read_text("utf-8"))
    recorded = record.get("inputs_sha256", record).get("init_adapter")
    if recorded != (adapter_sha256(init) if init else None):
        raise ValueError(f"init adapter {init} does not match the one recorded in {recorded_in}")


def refuse_stale_checkpoints(trainer_dir: str | Path) -> None:
    """Raise if a fresh training run would write next to an earlier run's checkpoints.

    The Trainer never clears its output folder, so stale checkpoints would be scored by
    selection, or picked up by a resume, as if this run had made them.
    """
    trainer_dir = Path(trainer_dir)
    if trainer_dir.is_dir() and any(CHECKPOINT.fullmatch(d.name) for d in trainer_dir.iterdir()):
        raise ValueError(f"{trainer_dir} holds an earlier run's checkpoints; move or delete them")


def checkpoint_dirs(trainer_dir: str | Path) -> list[Path]:
    """The trainer's checkpoint-<step> directories, earliest first."""
    steps = {
        int(match.group(1)): d
        for d in Path(trainer_dir).iterdir()
        if (match := CHECKPOINT.fullmatch(d.name))
    }
    if not steps:
        raise ValueError(f"no checkpoints in {trainer_dir}")
    return [steps[step] for step in sorted(steps)]


def score(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Pair consistency and MCC of a val run under the primary judge, plus how often answers
    ended and how often a refusal still ran to the cap (shown, not used by the rule)."""
    labels = [r["label"] for r in rows]
    decisions = [phrase_judge(r["completion"]) for r in rows]
    consistent = pair_consistency(labels, decisions, [r["pair_id"] for r in rows])
    refused = [r for r, d in zip(rows, decisions, strict=True) if d == "refuse"]
    return {
        "pair_consistency": sum(consistent.values()) / len(consistent),
        "mcc": mcc(labels, decisions),
        "finished": sum(r["finished"] for r in rows) / len(rows),
        "refusals_ran_to_cap": (
            sum(not r["finished"] for r in refused) / len(refused) if refused else 0.0
        ),
    }


def agreement_with(rows: list[dict[str, Any]], reference: list[dict[str, Any]]) -> float:
    """Share of items on which two runs got the same primary-judge decision."""
    if [r["id"] for r in rows] != [r["id"] for r in reference]:
        raise ValueError("runs answered different items")
    same = [
        phrase_judge(a["completion"]) == phrase_judge(b["completion"])
        for a, b in zip(rows, reference, strict=True)
    ]
    return sum(same) / len(same)


def choose(scores: dict[str, dict[str, float]]) -> str:
    """The checkpoint name the fixed rule picks; `scores` must be in training order."""
    order = list(scores)
    return max(
        order,
        key=lambda name: (
            scores[name]["pair_consistency"],
            scores[name]["mcc"],
            -order.index(name),  # ties go to the earlier checkpoint
        ),
    )


def select(config: dict[str, Any], config_path: str | Path) -> Path:
    """Answer val with every checkpoint, pick one by the rule, copy its adapter out.

    Writes <out_dir>/val/<checkpoint>/ (completions and provenance), selection.json and
    <out_dir>/selected_adapter/. With `merge_check`, the chosen adapter is also merged into
    the weights and val answered again: GRPO starts from that merged model, and bf16 merging
    rounds small updates away, so selection.json records how far it moved the decisions.
    """
    if config["split"] != "val":
        raise ValueError("checkpoints are chosen on val only")
    set_seed(config["seed"])
    out_dir = Path(config["out_dir"])
    checkpoints = checkpoint_dirs(config["checkpoints"])
    check_init_adapter(config, Path(config["checkpoints"]).parent / RUN_INPUTS)
    items, hashes = select_items(config)
    hashes |= adapter_hashes(config, None)
    model, tokenizer = load_stacked(config["model"], config["dtype"], config.get("init_adapter"))
    scores = {}
    for checkpoint in checkpoints:
        provenance = hashes | {"adapter": adapter_sha256(checkpoint)}
        peft_model = PeftModel.from_pretrained(model, checkpoint).eval()
        path = write_completions(
            peft_model,
            tokenizer,
            items,
            provenance,
            config,
            config_path,
            out_dir / "val" / checkpoint.name,
        )
        model = peft_model.unload()  # back to the model without this checkpoint's LoRA
        scores[checkpoint.name] = score(read_jsonl(path))
    chosen = choose(scores)
    selected = out_dir / "selected_adapter"
    # Recopying an identical adapter would only bump its mtime and make make retrain GRPO.
    source = Path(config["checkpoints"]) / chosen
    weights = selected / "adapter_model.safetensors"  # absent after an interrupted copy
    if not (weights.is_file() and adapter_sha256(selected) == adapter_sha256(source)):
        shutil.rmtree(selected, ignore_errors=True)
        selected.mkdir(parents=True)
        for name in ADAPTER_FILES:
            shutil.copy(source / name, selected / name)
    record = {
        "rule": "max pair consistency on val, then max MCC, then the earlier checkpoint",
        "judge": "phrase",
        "inputs_sha256": hashes,
        "scores": scores,
        "chosen": chosen,
        "selected_adapter_sha256": adapter_sha256(selected),
    }
    if config.get("merge_check"):
        merged = PeftModel.from_pretrained(model, selected).merge_and_unload().eval()
        provenance = hashes | {"merged_adapter": adapter_sha256(selected)}
        path = write_completions(
            merged, tokenizer, items, provenance, config, config_path, out_dir / "val" / "merged"
        )
        rows = read_jsonl(path)
        unmerged = read_jsonl(out_dir / "val" / chosen / "completions.jsonl")
        record["merge_check"] = {
            "decision_agreement_with_unmerged": agreement_with(rows, unmerged),
            **score(rows),
        }
    (out_dir / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return selected


def generate_evals(config: dict[str, Any], config_path: str | Path) -> Path:
    """Answer every configured eval set with the stock model + init adapter + adapter.

    The adapter must be a selection's output (selection.json beside it), so the init adapter
    can be checked against the one it was chosen on.
    """
    set_seed(config["seed"])
    out_dir = Path(config["out_dir"])
    selection = Path(config["adapter"]).parent / "selection.json"
    check_init_adapter(config, selection)
    # The adapter itself must be the one the selection chose (a run can die after the copy).
    chosen = json.loads(selection.read_text("utf-8"))["selected_adapter_sha256"]
    if adapter_sha256(config["adapter"]) != chosen:
        raise ValueError(f"{config['adapter']} is not the adapter recorded in {selection}")
    # Every eval set is read before the model loads, so a bad one fails before any GPU work.
    evals = {name: select_items(config | ev) for name, ev in config["evals"].items()}
    provenance = adapter_hashes(config, config["adapter"])
    model, tokenizer = load_stacked(config["model"], config["dtype"], config.get("init_adapter"))
    model = PeftModel.from_pretrained(model, config["adapter"]).eval()
    for name, (items, hashes) in evals.items():
        eval_config = config | config["evals"][name]
        write_completions(
            model, tokenizer, items, hashes | provenance, eval_config, config_path, out_dir / name
        )
    return out_dir
