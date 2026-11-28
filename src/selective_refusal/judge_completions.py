"""Judge completions files with a configured judge model and the refusal-phrase baseline."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from transformers import set_seed

from selective_refusal.env_info import collect_env_info
from selective_refusal.generate import load_model, model_revision
from selective_refusal.judge import JUDGE_PROMPT, judge, phrase_judge


def run(config: dict[str, Any], config_path: str | Path, completions: list[Path]) -> list[Path]:
    """Write verdicts_<name>.jsonl, the judge config and judge_<name>_meta.json beside each file.

    The meta file pins the judge model snapshot, the judge prompt, the exact completions file
    judged, and the environment.
    """
    if len({p.parent for p in completions}) != len(completions):
        raise ValueError("each completions file needs its own directory; outputs would collide")
    set_seed(config["seed"])
    name = config["name"]
    metas = [path.parent / f"judge_{name}_meta.json" for path in completions]
    # Every meta goes first and is rewritten last, so a crash anywhere (even loading the
    # model) leaves verdicts without a meta, which loaders reject.
    for meta_path in metas:
        meta_path.unlink(missing_ok=True)
    model, tokenizer = load_model(config["model"], config["dtype"])
    revision = model_revision(config["model"])
    prompt_sha256 = hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()
    env = collect_env_info()
    written = []
    for path, meta_path in zip(completions, metas, strict=True):
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        verdicts = judge(
            model,
            tokenizer,
            [(r["text"], r["completion"]) for r in rows],
            config["batch_size"],
            config.get("chat_template_kwargs"),
        )
        out = path.parent / f"verdicts_{name}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for row, verdict in zip(rows, verdicts, strict=True):
                # Item fields differ between the look-alike prompts and the fixed prompt sets;
                # the request and the answer stay in the completions file only.
                record = {
                    **{k: v for k, v in row.items() if k not in ("text", "completion")},
                    "decision": verdict.decision,
                    "probs": verdict.probs,
                    "confidence": verdict.confidence,
                    "letter_mass": verdict.letter_mass,
                    "phrase_decision": phrase_judge(row["completion"]),
                }
                f.write(json.dumps(record) + "\n")
        shutil.copy(config_path, path.parent / f"judge_{name}.yaml")
        meta = {
            "model_revision": revision,
            "completions_file": path.name,
            "completions_sha256": hashlib.sha256(raw).hexdigest(),
            "judge_prompt_sha256": prompt_sha256,
            "env": env,
        }
        meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
        written.append(out)
    return written
