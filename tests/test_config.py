import pytest

from selective_refusal.config import load_config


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
