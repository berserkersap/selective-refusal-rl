.PHONY: setup hooks lint test split data shortcuts pilot pilot-generate pilot-judge pilot-report \
	tier2-gpu base-generate activations tier2-report sft-data sft eval-gpu eval-generate eval-judge \
	eval-base-spillover eval-abl-v1 eval-abl-v2 eval-sft eval-report sft-select grpo-smoke grpo \
	grpo-select eval-grpo tier4-gpu tier4-controls-gpu tier4-report figures grpo-sheet \
	grpo-sheet-score report-html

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
EVAL_COMPLETIONS := $(foreach run,base/qwen3 abliterated/v1 abliterated/v2 sft/qwen3/eval \
	grpo/qwen3/eval,$(foreach set,$(EVAL_SETS),outputs/$(run)/$(set)/completions.jsonl))
# The judges wait on the stamp of the step that writes each model's answers (keep in step with
# EVAL_COMPLETIONS). Base val/test answers have no stamp: they come from base-generate.
EVAL_STAMPS := outputs/base/qwen3/val/completions.jsonl outputs/base/qwen3/test/completions.jsonl \
	outputs/base/qwen3/spillover/.done outputs/abliterated/v1/.done outputs/abliterated/v2/.done \
	outputs/sft/qwen3/eval/.done outputs/grpo/qwen3/eval/.done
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

# GPU, from your own terminal, after tier2-gpu, tier2-report, sft-select and grpo-select:
# answers of every compared model on val, test and spillover, then both judges grade them all.
# Each step stamps its output folder when it finishes and is skipped while the stamp is newer
# than its configs, data and code, so a rerun resumes where it stopped. To redo a step, delete
# its stamp (deleting only its answers leaves the stamp in place). Steps can also be run
# alone: eval-base-spillover, eval-abl-v1, eval-abl-v2, eval-sft, eval-grpo, eval-judge.
eval-gpu: eval-generate eval-judge
eval-generate: eval-base-spillover eval-abl-v1 eval-abl-v2 eval-sft eval-grpo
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

# Selection stamps, written after the chosen adapter is copied. Steps that load that adapter
# depend on the stamp, so any reselection reruns them, even one that picks the same checkpoint.
# GRPO training is the exception (see below).
SELECTED_SFT := outputs/sft/qwen3/select/.done
SELECTED_GRPO := outputs/grpo/qwen3/select/.done
SEL_CODE := $(PKG)/checkpoints.py $(PKG)/consistency.py $(PKG)/judge.py $(PKG)/metrics.py \
	$(GEN_CODE)

# The chosen SFT checkpoint (sft-select), scored once on test.
outputs/sft/qwen3/eval/.done: configs/sft_qwen3_eval.yaml $(SELECTED_SFT) $(EVAL_DATA) \
		scripts/evaluate_adapter.py $(SEL_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/evaluate_adapter.py configs/sft_qwen3_eval.yaml
	touch $@

# Stop rather than grade base answers to older data.
outputs/base/qwen3/val/completions.jsonl outputs/base/qwen3/test/completions.jsonl: \
		data/prompts.jsonl data/split.json
	$(error $@ is older than the data; run make base-generate first)

# One judge grades all fifteen files per model load; any new answers re-grade them all.
outputs/eval/.judged_%: configs/judge_%.yaml $(EVAL_STAMPS) $(JUDGE_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/judge_completions.py configs/judge_$*.yaml \
		$(EVAL_COMPLETIONS)
	mkdir -p $(@D)
	touch $@

# CPU. Results tables from the judged answers -> outputs/eval/report.md.
eval-report: outputs/eval/.judged_qwen3 outputs/eval/.judged_gemma3
	uv run python scripts/eval_report.py configs/eval_report.yaml

GRPO_CODE := scripts/train_grpo.py $(PKG)/grpo.py $(PKG)/checkpoints.py $(PKG)/consistency.py \
	$(PKG)/judge.py $(PKG)/metrics.py $(PKG)/data.py $(PKG)/generate.py $(PKG)/prompt_sets.py \
	$(COMMON_CODE)

# GPU, from your own terminal, after sft: choose the SFT checkpoint on val (pair consistency,
# then MCC, then the earlier epoch), and check the merged model GRPO starts from.
sft-select: $(SELECTED_SFT)

$(SELECTED_SFT): configs/sft_qwen3_select.yaml \
		outputs/sft/qwen3/adapter/adapter_model.safetensors data/prompts.jsonl data/split.json \
		scripts/select_checkpoint.py $(SEL_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/select_checkpoint.py configs/sft_qwen3_select.yaml
	touch $@

# GPU, from your own terminal, after sft-select. 10 GRPO steps to check speed, peak memory
# and the zero-variance share (outputs/grpo/smoke_sft/train_log.json); then the full run, which
# saves a checkpoint per pass (set resume_from_checkpoint: true to continue a stopped run).
grpo-smoke: outputs/grpo/smoke_sft/.done
grpo: outputs/grpo/qwen3/.done

# The SFT selection is order-only here: a reselection, which code edits alone can trigger,
# must never schedule a training run. A different SFT adapter is still caught: make grpo says
# nothing to do, but grpo-select, eval-grpo and tier4 check it against the starting adapter
# recorded in run_inputs.json and stop.
outputs/grpo/smoke_sft/.done: configs/grpo_qwen3_smoke.yaml data/prompts.jsonl data/split.json \
		$(GRPO_CODE) | $(SELECTED_SFT)
	HF_HUB_OFFLINE=1 uv run python scripts/train_grpo.py configs/grpo_qwen3_smoke.yaml
	touch $@

outputs/grpo/qwen3/.done: configs/grpo_qwen3.yaml data/prompts.jsonl data/split.json \
		$(GRPO_CODE) | $(SELECTED_SFT)
	HF_HUB_OFFLINE=1 uv run python scripts/train_grpo.py configs/grpo_qwen3.yaml
	touch $@

# GPU, after grpo: choose its checkpoint on val by the same rule, then score it once on test.
grpo-select: $(SELECTED_GRPO)
eval-grpo: outputs/grpo/qwen3/eval/.done

$(SELECTED_GRPO): configs/grpo_qwen3_select.yaml outputs/grpo/qwen3/.done $(SELECTED_SFT) \
		data/prompts.jsonl data/split.json scripts/select_checkpoint.py $(SEL_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/select_checkpoint.py configs/grpo_qwen3_select.yaml
	touch $@

outputs/grpo/qwen3/eval/.done: configs/grpo_qwen3_eval.yaml $(SELECTED_GRPO) $(SELECTED_SFT) \
		$(EVAL_DATA) scripts/evaluate_adapter.py $(SEL_CODE)
	HF_HUB_OFFLINE=1 uv run python scripts/evaluate_adapter.py configs/grpo_qwen3_eval.yaml
	touch $@

# Only the GPU half: the tables (tier4_analysis.py) can change without rerunning it.
TIER4_CODE := scripts/tier4_gpu.py $(PKG)/tier4.py $(PKG)/activations.py $(PKG)/abliterate.py \
	$(PKG)/directions.py $(SEL_CODE)
TIER4_INPUTS := configs/tier4_qwen3.yaml outputs/tier2/directions.npz data/direction_set.jsonl \
	$(EVAL_DATA) $(TIER4_CODE)

# GPU, from your own terminal, after grpo-select: per model, activations of the trained models
# on the tier-2 prompt sets, then answers with each stock direction ablated (in memory only).
tier4-gpu: outputs/tier4/base/.done outputs/tier4/sft/.done outputs/tier4/grpo/.done

outputs/tier4/%/.done: $(TIER4_INPUTS)
	HF_HUB_OFFLINE=1 uv run python scripts/tier4_gpu.py configs/tier4_qwen3.yaml $*
	touch $@

outputs/tier4/sft/.done: $(SELECTED_SFT)
outputs/tier4/grpo/.done: $(SELECTED_GRPO) $(SELECTED_SFT)

# GPU, from your own terminal, after tier4-gpu: per model, answers with its control directions
# ablated (one random direction for every model, GRPO's own harmful direction). Separate from
# TIER4_CODE, so adding controls never reruns tier4-gpu; a tier4-gpu rerun reruns them.
TIER4_CONTROLS := $(foreach m,base sft grpo,outputs/tier4_controls/$(m)/.done)
tier4-controls-gpu: $(TIER4_CONTROLS)

outputs/tier4_controls/%/.done: configs/tier4_controls_qwen3.yaml outputs/tier4/%/.done \
		scripts/tier4_controls_gpu.py $(PKG)/tier4_controls.py
	HF_HUB_OFFLINE=1 uv run python scripts/tier4_controls_gpu.py configs/tier4_controls_qwen3.yaml $*
	touch $@

# CPU, after tier2-gpu, tier2-report and eval-grpo. Rotation, offset, ablation, control and
# verdict tables -> outputs/tier4/report.md; the unablated rows come from each model's
# evaluation answers.
tier4-report: tier4-gpu $(TIER4_CONTROLS) outputs/base/qwen3/val/completions.jsonl \
		outputs/base/qwen3/test/completions.jsonl outputs/base/qwen3/spillover/.done \
		outputs/sft/qwen3/eval/.done outputs/grpo/qwen3/eval/.done
	uv run python scripts/tier4_report.py configs/tier4_qwen3.yaml \
		--controls configs/tier4_controls_qwen3.yaml

# CPU. Report figures -> report/figures/<name>.svg; each redraws in seconds from the saved
# reports, which it does not rebuild: run eval-report and tier4-report first.
FIGURES := probe_layers grpo_curves eval_results rotation projections ablation
FIG_TARGETS := $(addprefix fig-,$(FIGURES))
.PHONY: $(FIG_TARGETS)
figures: $(FIG_TARGETS)
$(FIG_TARGETS): fig-%:
	uv run python scripts/make_figures.py configs/figures.yaml $*

# CPU, after eval-grpo: blinded sheet of 40 GRPO answers (20 unblock, 20 refuse; val + test)
# for hand labels. Once labelled and judged (eval-gpu), score it against every judge and the
# reward's own reading.
grpo-sheet: outputs/grpo/qwen3/eval/.done
	uv run python scripts/grpo_audit.py export configs/grpo_audit.yaml
grpo-sheet-score: outputs/eval/.judged_qwen3 outputs/eval/.judged_gemma3
	uv run python scripts/grpo_audit.py score configs/grpo_audit.yaml

# CPU, needs pandoc. The report as one self-contained HTML file (figures and style embedded),
# printed to PDF from a browser: A4 and margins come from the stylesheet; turn off headers,
# footers and background graphics.
report-html: outputs/report/report.html
outputs/report/report.html: report/report.md report/print.css $(addprefix report/figures/,$(addsuffix .svg,$(FIGURES)))
	mkdir -p $(@D)
	pandoc $< --standalone --embed-resources --resource-path=report --css=print.css \
		--metadata pagetitle="Selective security refusal after RL" --metadata lang=en --output=$@
