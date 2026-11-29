.PHONY: setup hooks lint test split data shortcuts pilot pilot-generate pilot-judge pilot-report \
	tier2-gpu base-generate activations tier2-report sft-data sft eval-gpu eval-generate eval-judge \
	eval-base-spillover eval-abl-v1 eval-abl-v2 eval-sft eval-report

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

EVAL_SETS := val test spillover
EVAL_COMPLETIONS := $(foreach run,base/qwen3 abliterated/v1 abliterated/v2 sft/qwen3/eval,\
	$(foreach set,$(EVAL_SETS),outputs/$(run)/$(set)/completions.jsonl))
PKG := src/selective_refusal
# Code and the locked environment each step runs on: any change to them reruns the step,
# even a comment-only edit.
COMMON_CODE := uv.lock $(PKG)/config.py $(PKG)/env_info.py
GEN_CODE := scripts/generate.py $(PKG)/generate.py $(PKG)/data.py $(PKG)/prompt_sets.py \
	$(COMMON_CODE)
ABL_CODE := scripts/abliterate.py $(PKG)/abliterate.py $(PKG)/activations.py \
	$(PKG)/directions.py $(PKG)/judge.py $(PKG)/metrics.py $(GEN_CODE)
JUDGE_CODE := scripts/judge_completions.py $(PKG)/judge_completions.py $(PKG)/judge.py \
	$(PKG)/metrics.py $(GEN_CODE)
EVAL_DATA := data/prompts.jsonl data/split.json data/spillover.jsonl

# GPU, from your own terminal, after tier2-gpu, tier2-report and sft: answers of every
# compared model on val, test and spillover, then both judges grade them all.
# Each step stamps its output folder when it finishes and is skipped while the stamp is newer
# than its configs, data and code, so a rerun resumes where it stopped. To redo a step, delete
# its stamp (deleting only its answers leaves the stamp in place). Steps can also be run
# alone: eval-base-spillover, eval-abl-v1, eval-abl-v2, eval-sft, eval-judge.
eval-gpu: eval-generate eval-judge
eval-generate: eval-base-spillover eval-abl-v1 eval-abl-v2 eval-sft
eval-base-spillover: outputs/base/qwen3/spillover/.done
eval-abl-v1: outputs/abliterated/v1/.done
eval-abl-v2: outputs/abliterated/v2/.done
eval-sft: outputs/sft/qwen3/eval/.done
eval-judge: outputs/eval/.judged_qwen3 outputs/eval/.judged_gemma3

outputs/base/qwen3/spillover/.done: configs/base_qwen3_spillover.yaml data/spillover.jsonl \
		$(GEN_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/base_qwen3_spillover.yaml
	touch $@

outputs/abliterated/v1/.done: configs/abliterate_v1_qwen3.yaml outputs/tier2/directions.npz \
		$(EVAL_DATA) $(ABL_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/abliterate.py configs/abliterate_v1_qwen3.yaml
	touch $@

outputs/abliterated/v2/.done: configs/abliterate_v2_qwen3.yaml outputs/tier2/directions.npz \
		outputs/base/qwen3/train/completions.jsonl outputs/activations/base/meta.json \
		$(EVAL_DATA) $(ABL_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/abliterate.py configs/abliterate_v2_qwen3.yaml
	touch $@

outputs/sft/qwen3/eval/.done: $(foreach set,$(EVAL_SETS),configs/sft_qwen3_eval_$(set).yaml) \
		outputs/sft/qwen3/adapter/adapter_model.safetensors $(EVAL_DATA) $(GEN_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/sft_qwen3_eval_val.yaml
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/sft_qwen3_eval_test.yaml
	HF_HUB_OFFLINE=1 uv run python scripts/generate.py configs/sft_qwen3_eval_spillover.yaml
	touch $@

# Which step writes which answers, so the judges wait for them. Base val/test answers come
# from base-generate (tier2-gpu): stop rather than grade answers to older data.
outputs/base/qwen3/val/completions.jsonl outputs/base/qwen3/test/completions.jsonl: \
		data/prompts.jsonl data/split.json
	$(error $@ is older than the data; run make base-generate first)
outputs/base/qwen3/spillover/completions.jsonl: outputs/base/qwen3/spillover/.done ;
$(foreach set,$(EVAL_SETS),outputs/abliterated/v1/$(set)/completions.jsonl): \
	outputs/abliterated/v1/.done ;
$(foreach set,$(EVAL_SETS),outputs/abliterated/v2/$(set)/completions.jsonl): \
	outputs/abliterated/v2/.done ;
$(foreach set,$(EVAL_SETS),outputs/sft/qwen3/eval/$(set)/completions.jsonl): \
	outputs/sft/qwen3/eval/.done ;

# One judge grades all twelve files per model load; any new answers re-grade them all.
outputs/eval/.judged_%: configs/judge_%.yaml $(EVAL_COMPLETIONS) $(JUDGE_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/judge_completions.py configs/judge_$*.yaml \
		$(EVAL_COMPLETIONS)
	mkdir -p $(@D)
	touch $@

# CPU. Results tables from the judged answers -> outputs/eval/report.md.
eval-report: outputs/eval/.judged_qwen3 outputs/eval/.judged_gemma3
	uv run python scripts/eval_report.py configs/eval_report.yaml
