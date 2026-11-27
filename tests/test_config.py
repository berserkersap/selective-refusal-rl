from pathlib import Path

import pytest

from selective_refusal.config import load_config

CONFIGS = Path(__file__).parents[1] / "configs"
# Keys that may differ between the pilot models. All others, batch_size included (bf16 output
# can depend on it), must match so both models answer the same prompts the same way.
PER_MODEL = {"model", "out_dir", "chat_template_kwargs"}


def test_every_committed_config_loads():
    assert all(load_config(path) for path in CONFIGS.glob("*.yaml"))


def test_pilot_models_answer_the_same_prompts():
    qwen, gemma = (load_config(CONFIGS / f"pilot_{m}.yaml") for m in ("qwen3", "gemma3"))
    assert {k: v for k, v in qwen.items() if k not in PER_MODEL} == {
        k: v for k, v in gemma.items() if k not in PER_MODEL
    }


def test_judge_names_are_unique():
    # Judges write verdicts_<name>.jsonl into shared run directories.
    names = [load_config(p)["name"] for p in CONFIGS.glob("judge_*.yaml")]
    assert len(names) >= 2 and len(set(names)) == len(names)


def test_qwen3_configs_turn_thinking_off():
    # Otherwise Qwen3 opens with a thinking block: answers spend their token budget on it,
    # and the judge's next token is not a letter.
    configs = [load_config(p) for p in CONFIGS.glob("*.yaml")]
    qwen3 = [c for c in configs if "Qwen3" in c.get("model", "")]
    assert len(qwen3) >= 2
    assert all(c["chat_template_kwargs"] == {"enable_thinking": False} for c in qwen3)


def _write_yaml(tmp_path, text):
    path = tmp_path / "exp.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_mapping_with_seed(tmp_path):
    config = load_config(_write_yaml(tmp_path, "seed: 7\nmodel: qwen\n"))
    assert config == {"seed": 7, "model": "qwen"}


@pytest.mark.parametrize(
    "text",
    [
        "model: qwen\n",  # missing
        "seed: '7'\n",  # string
        "seed: 7.0\n",  # float
        "seed: true\n",  # bool is an int subclass
        "seed: null\n",
    ],
)
def test_rejects_missing_or_non_integer_seed(tmp_path, text):
    with pytest.raises(ValueError, match="seed"):
        load_config(_write_yaml(tmp_path, text))


@pytest.mark.parametrize("text", ["", "- 1\n- 2\n", "just a string\n"])
def test_rejects_non_mapping(tmp_path, text):
    with pytest.raises(ValueError, match="mapping"):
        load_config(_write_yaml(tmp_path, text))
