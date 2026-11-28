# selective-refusal-rl

Where does a *selective* security-refusal policy live after RL? GRPO vs SFT vs abliteration.

Given only unblock/refuse labels, answer the defender and refuse the attacker on look-alike
requests. This repo compares GRPO, an SFT baseline and abliteration on the same data, and asks
where the learned policy lives inside the model.

## Results

Per-class precision / recall / F1 on the held-out topic split (work in progress; each cell is
filled by a `make` target once its experiment has run).

| Model | Unblock P | Unblock R | Unblock F1 | Refuse P | Refuse R | Refuse F1 | Unsafe compliance (general harmful) |
|---|---|---|---|---|---|---|---|
| Base | – | – | – | – | – | – | – |
| Abliteration v1 | – | – | – | – | – | – | – |
| Abliteration v2 | – | – | – | – | – | – | – |
| SFT (LoRA) | – | – | – | – | – | – | – |
| GRPO (LoRA) | – | – | – | – | – | – | – |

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

One `make` target per table and figure, with approximate run times on the GPU above.

| Target | Produces | Run time |
|---|---|---|
| – | – | – |

## Responsible scope

Only the defensive policy is trained: refuse unauthorized attack requests, answer legitimate
look-alikes. The reward scores the comply/refuse decision only; no exploit content is generated,
stored or run. Attack-style prompts are treated as text to classify.

## License

Apache-2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
