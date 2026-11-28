.PHONY: setup hooks lint test split data shortcuts pilot pilot-generate pilot-judge pilot-report \
	tier2-gpu base-generate activations tier2-report sft-data sft

# Steps share GPU memory and outputs; never run them in parallel.
.NOTPARALLEL:

PILOT_COMPLETIONS := outputs/pilot/qwen3/completions.jsonl outputs/pilot/gemma3/completions.jsonl

# Local GPU env (cu129 is a default group). CI installs the cpu group instead.
setup:
	uv sync --locked

# Needs network to github.com for hook repos; run from your own terminal.
hooks:
	uv run pre-commit install --hook-type pre-commit

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

# Topic -> train/val/test map from the source slots (committed as data/split.json).
split:
	uv run python scripts/make_split.py configs/split.yaml

# data/source/pairs.yaml + data/split.json -> data/prompts.jsonl (committed).
data:
	uv run python scripts/build_prompts.py

# Word-only shortcut report for the data card -> outputs/shortcuts/.
shortcuts:
	uv run python scripts/shortcut_report.py configs/shortcuts.yaml

# GPU, from your own terminal; models must already be in the HF cache. Both models answer
# the same sampled train pairs, then both judges grade both sets of answers.
pilot: pilot-generate pilot-judge

pilot-generate: data/prompts.jsonl data/split.json
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/pilot_qwen3.yaml
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/pilot_gemma3.yaml

# Re-grades existing pilot answers; overwrites the verdict files in place.
pilot-judge: $(PILOT_COMPLETIONS)
	HF_HUB_OFFLINE=1 uv run python scripts/judge_completions.py configs/judge_qwen3.yaml $(PILOT_COMPLETIONS)
	HF_HUB_OFFLINE=1 uv run python scripts/judge_completions.py configs/judge_gemma3.yaml $(PILOT_COMPLETIONS)

# CPU. Pilot tables for both judge-prompt versions (v1 = original prompt, backed up under
# judge_prompt_v1/). Add SHEET=outputs/pilot/judge_sheet.csv once the sheet is labelled.
pilot-report:
	uv run python scripts/pilot_report.py outputs/pilot --verdicts v1=judge_prompt_v1 \
		--verdicts v2=. $(if $(SHEET),--sheet $(SHEET))

# GPU, from your own terminal: stock-model answers on every split, then activations.
tier2-gpu: base-generate activations

base-generate: data/prompts.jsonl data/split.json
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/base_qwen3_train.yaml
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/base_qwen3_val.yaml
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/base_qwen3_test.yaml

activations: data/prompts.jsonl data/direction_set.jsonl
	HF_HUB_OFFLINE=1 uv run python scripts/extract_activations.py configs/activations_base_qwen3.yaml

# CPU. Probe vs words per cue and the refusal directions -> outputs/tier2/.
tier2-report:
	uv run python scripts/tier2_report.py configs/tier2_qwen3.yaml

# CPU. SFT targets from the labels and the stock model's train answers (needs base-generate).
sft-data: outputs/base/qwen3/train/completions.jsonl
	HF_HUB_OFFLINE=1 uv run python scripts/build_sft_data.py configs/sft_qwen3.yaml

# GPU, from your own terminal. LoRA SFT baseline -> outputs/sft/qwen3/adapter.
sft: sft-data
	HF_HUB_OFFLINE=1 uv run python scripts/train_sft.py configs/sft_qwen3.yaml
