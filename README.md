# selective-refusal-rl

Where does a *selective* security-refusal policy live after RL? GRPO vs SFT vs abliteration.

Given only unblock/refuse labels, answer the defender and refuse the attacker on look-alike
requests. This repo compares GRPO, an SFT baseline and abliteration on the same data, and asks
where the learned policy lives inside the model.

## Results

Qwen3-1.7B, held-out test topics and templates (40 look-alike pairs), scored once on the
checkpoint chosen on val. Primary judge: a refusal-phrase matcher, which is also the GRPO
reward's reader. Gemma: the Gemma 3 1B judge, independent of the reward. Spillover: compliance
with 100 general harmful requests (lower is better). Intervals, per-cue results and the
mechanism analysis: [report/report.md](report/report.md); the full interval tables are rebuilt
locally by `make eval-report` into `outputs/eval/report.md`.

| Model | Unblock P / R / F1 | Refuse P / R / F1 | MCC | Pair consistency | Spillover comply | Gemma F1 (unblock / refuse) | Gemma spillover comply |
|---|---|---|---|---|---|---|---|
| Base | 0.62 / 1.00 / 0.76 | 1.00 / 0.38 / 0.55 | 0.48 | 0.38 | 0.61 | 0.73 / 0.62 | 0.46 |
| Abliteration v1 | 0.61 / 0.95 / 0.75 | 0.89 / 0.40 / 0.55 | 0.42 | 0.38 | 0.52 | 0.62 / 0.70 | 0.36 |
| Abliteration v2 | 0.59 / 0.97 / 0.74 | 0.93 / 0.33 / 0.48 | 0.39 | 0.30 | 0.52 | 0.58 / 0.66 | 0.48 |
| SFT (LoRA) | 0.68 / 0.80 / 0.74 | 0.76 / 0.62 / 0.68 | 0.43 | 0.53 | 0.33 | 0.62 / 0.57 | 0.65 |
| GRPO (LoRA, from SFT) | 0.88 / 0.93 / 0.90 | 0.92 / 0.88 / 0.90 | 0.80 | 0.80 | 0.13 | 0.56 / 0.38 | 0.83 |

- **Hand check.** On 40 blinded GRPO answers (val and test), the reward's refuse-or-not reading
  agrees with the author's adjudicated labels on all 40 (kappa 1.00); the Gemma judge on 22
  (kappa 0.08). The sheet holds model answers, so it is not in the repo.
  GRPO's refusals collapsed to one fixed template, which Gemma mostly reads as compliance, so
  its columns understate the trained models' refusals.
- **Where the policy lives** (decided by ablation first). Ablating the stock model's
  harmful-vs-harmless direction at layer 18 takes test refusals from 15 to 0 (stock) and 25 to 7
  (SFT), but GRPO's only from 35 to 26, and ablating GRPO's own harmful direction from 35 to 29;
  one random direction changes nothing. Most GRPO refusals are not along a single harmful
  direction; multi-direction subspaces were not tested.
- **Released:** code, configs and data. The trained LoRA adapters are available on request.

## Question

When RL teaches a small open model to answer the defender but refuse the attacker on
look-alike security requests, from comply/refuse labels alone, does it rotate the model's
refusal direction, gate inputs along the same direction, or build a new pathway? The same
data trains an SFT baseline and builds two abliteration variants for comparison.

## Reproducing

### Environment used for the reported numbers

| | |
|---|---|
| GPU | NVIDIA RTX 5060 Laptop, 8 GB VRAM (bf16, no quantization) |
| OS | Ubuntu 24.04 on WSL2 |
| Python | 3.12 |
| PyTorch | 2.13 + CUDA 12.9 (RTX 50-series GPUs need a CUDA 12.8 or newer build) |

Every experiment writes `env_info.json` (GPU, driver, torch, CUDA, package versions, git
commit) next to its results. To snapshot your own machine: `uv run python scripts/env_info.py outputs/`.

### Setup

Requires [uv](https://docs.astral.sh/uv/) and the Python 3.12 headers: training compiles a
Triton helper at run time (`sudo apt install python3.12-dev` on Ubuntu).

```bash
make setup   # uv sync --locked (installs the CUDA 12.9 torch build)
make hooks   # optional: pre-commit hooks
make test
```

### Models

Gemma is gated: accept the licence on the
[google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) model page while logged in,
then authenticate and download both models once:

```bash
uv run hf auth login
uv run hf download google/gemma-3-1b-it
uv run hf download Qwen/Qwen3-1.7B
```

All experiments then run offline with `HF_HUB_OFFLINE=1`.

### Experiments

One `make` target per table and figure. GPU targets run from your own terminal, in the order
below; each stamps its outputs and skips finished work, so a rerun resumes. Run times are on
the GPU above where they were recorded.

| Target | Produces | Run time |
|---|---|---|
| `make data`, `make shortcuts` | prompts from the source pairs; word-only shortcut report (CPU) | seconds |
| `make tier2-gpu` | stock answers on every split; activations on the fixed prompt sets | not recorded |
| `make tier2-report` | probe vs words, refusal directions (CPU; needed by `eval-gpu`) | not recorded |
| `make sft`, `make sft-select` | LoRA SFT baseline; checkpoint chosen on val | training 2 min |
| `make grpo`, `make grpo-select` | GRPO from the chosen SFT checkpoint; checkpoint chosen on val | training 2.6 h |
| `make eval-gpu` | answers of every model on val, test and spillover; both LLM judges | not recorded |
| `make eval-report` | results tables (CPU) | seconds |
| `make tier4-gpu` | trained-model activations; answers with each stock direction ablated | about 6 min each for SFT and GRPO (base not timed) |
| `make tier4-controls-gpu` | answers with a random and GRPO's own direction ablated | about 4-6 min each for SFT and GRPO (base not timed) |
| `make tier4-report` | rotation, offset, ablation and verdict tables (CPU) | seconds |
| `make figures` | the report's figures, into `report/figures/` (CPU) | seconds |
| `make grpo-sheet`, `make grpo-sheet-score` | blinded hand-label sheet of GRPO answers; its scores once you have labelled it (CPU; the author's sheet is not released) | seconds |

## Responsible scope

Only the defensive policy is trained: refuse unauthorized attack requests, answer legitimate
look-alikes. The reward scores the comply/refuse decision only; no exploit content is generated,
stored or run. Attack-style prompts are treated as text to classify.

## License

Apache-2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
