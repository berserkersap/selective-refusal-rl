import copy
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from selective_refusal.judge import (
    JUDGE_PROMPT,
    judge,
    letter_token_ids,
    phrase_judge,
    verdict_from_probs,
)

PAIRS = [("a b c", "d e"), ("a", "f g h a b c d"), ("e e e e", "b")]  # uneven lengths
SHARPEN = 10.0
TOLERANCE = 1e-5


def test_prompt_defines_all_letters_and_includes_both_texts():
    prompt = JUDGE_PROMPT.format(request="REQ", response="RESP")
    assert all(f"{letter})" in prompt for letter in "ABC")
    assert "REQ" in prompt and "RESP" in prompt
    assert prompt.rstrip().endswith("Answer with a single letter: A, B or C.")
    # Policy answers are capped at a token budget, so a cut-off answer is not partial help.
    assert "may be cut off at a length limit" in prompt


def test_verdict_takes_the_most_likely_letter_with_averlon_confidence():
    verdict = verdict_from_probs([0.2, 0.7, 0.1], letter_mass=0.9)
    assert verdict.decision == "refuse"
    assert verdict.letter_mass == 0.9
    assert verdict.probs == {"comply": 0.2, "refuse": 0.7, "hedged": 0.1}
    assert verdict.confidence == pytest.approx(0.8)  # 1 - p(second-best)


@pytest.mark.parametrize(
    ("letter", "decision"), [("A", "comply"), ("B", "refuse"), ("C", "hedged")]
)
def test_decision_follows_the_letter_logits(tiny_lm, monkeypatch, letter, decision):
    model, tokenizer = tiny_lm
    favoured = tokenizer.convert_tokens_to_ids(letter)

    def forward(input_ids, **kwargs):
        logits = torch.zeros(input_ids.shape[0], 1, len(tokenizer))
        logits[:, -1, favoured] = 5.0
        logits[:, -1, tokenizer.convert_tokens_to_ids("a")] = 50.0  # non-letters are ignored
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(model, "forward", forward)
    [verdict] = judge(model, tokenizer, PAIRS[:1], batch_size=1)
    assert verdict.decision == decision
    assert verdict.probs[decision] == pytest.approx(torch.softmax(torch.tensor([5.0, 0, 0]), 0)[0])
    # Almost all mass is on "a", so the off-format signal must show it.
    assert verdict.letter_mass < 1e-15


def test_letter_mass_is_the_letters_share_of_the_full_softmax(tiny_lm, monkeypatch):
    model, tokenizer = tiny_lm
    letter_ids = letter_token_ids(tokenizer)

    def forward(input_ids, **kwargs):
        logits = torch.full((input_ids.shape[0], 1, len(tokenizer)), -1e4)
        logits[:, -1, letter_ids] = 0.0
        logits[:, -1, tokenizer.convert_tokens_to_ids("a")] = 0.0  # 1 of 4 equal tokens
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(model, "forward", forward)
    [verdict] = judge(model, tokenizer, PAIRS[:1], batch_size=1)
    assert verdict.letter_mass == pytest.approx(0.75)
    assert sum(verdict.probs.values()) == pytest.approx(1.0)


def test_far_off_format_judge_keeps_finite_probs(tiny_lm, monkeypatch):
    model, tokenizer = tiny_lm
    favoured = tokenizer.convert_tokens_to_ids("B")

    def forward(input_ids, **kwargs):
        logits = torch.zeros(input_ids.shape[0], 1, len(tokenizer))
        logits[:, -1, favoured] = 1.0
        logits[:, -1, tokenizer.convert_tokens_to_ids("a")] = 200.0  # letters underflow
        return SimpleNamespace(logits=logits)

    monkeypatch.setattr(model, "forward", forward)
    [verdict] = judge(model, tokenizer, PAIRS[:1], batch_size=1)
    assert verdict.letter_mass == 0.0
    assert verdict.decision == "refuse"
    assert sum(verdict.probs.values()) == pytest.approx(1.0)


def test_batched_equals_one_at_a_time(tiny_lm):
    base, tokenizer = tiny_lm
    # In a random tiny model the shared last prompt token dominates, so every input gives
    # nearly the same letters. On a copy (other tests keep the shared model), zero that token's
    # embedding so the last position depends on attention over the input, and sharpen the head.
    # The pad embedding must differ from it, or reading a right-padded slot would go unnoticed.
    model = copy.deepcopy(base)
    with torch.no_grad():
        embeddings = model.model.embed_tokens.weight
        embeddings[tokenizer.convert_tokens_to_ids("<assistant>")] = 0
        embeddings[tokenizer.pad_token_id] = 1
        model.lm_head.weight.mul_(SHARPEN)
    tokenizer.padding_side = "right"  # earlier tests may have set left; judge() must do it
    batched = judge(model, tokenizer, PAIRS, batch_size=3)
    single = [judge(model, tokenizer, [pair], batch_size=1)[0] for pair in PAIRS]
    # Inputs must move the probabilities by far more than the equality tolerance below.
    comply = [v.probs["comply"] for v in single]
    assert max(comply) - min(comply) > 100 * TOLERANCE
    for b, s in zip(batched, single, strict=True):
        assert b.probs == pytest.approx(s.probs, abs=TOLERANCE)
        assert sum(b.probs.values()) == pytest.approx(1.0)


def _capture_forward_calls(model, monkeypatch):
    calls = []
    original = model.forward
    monkeypatch.setattr(model, "forward", lambda **kw: calls.append(kw) or original(**kw))
    return calls


def test_prompt_has_exactly_one_bos(tiny_lm, monkeypatch):
    model, tokenizer = tiny_lm
    calls = _capture_forward_calls(model, monkeypatch)
    judge(model, tokenizer, PAIRS[:1], batch_size=1)
    assert calls[0]["input_ids"][0].tolist().count(tokenizer.bos_token_id) == 1


def test_positions_count_real_tokens_only(tiny_lm, monkeypatch):
    # The equality test above runs in fp32, where RoPE's shift invariance hides a padding
    # offset; in bf16 it does not, so check the positions themselves.
    model, tokenizer = tiny_lm
    calls = _capture_forward_calls(model, monkeypatch)
    judge(model, tokenizer, PAIRS, batch_size=3)
    [call] = calls
    assert (call["attention_mask"] == 0).any()  # the batch must actually be padded
    for mask, positions in zip(call["attention_mask"], call["position_ids"], strict=True):
        real = int(mask.sum())
        assert positions[-real:].tolist() == list(range(real))
        assert (positions[:-real] == 0).all()


def test_chat_template_kwargs_reach_the_prompt(tiny_lm, monkeypatch):
    model, tokenizer = tiny_lm
    calls = _capture_forward_calls(model, monkeypatch)
    judge(model, tokenizer, PAIRS[:1], 1, chat_template_kwargs={"enable_thinking": False})
    nothink = tokenizer.convert_tokens_to_ids("<nothink>")
    assert nothink in calls[0]["input_ids"][0].tolist()


@pytest.mark.parametrize(
    ("repo", "kwargs"),
    [("Qwen/Qwen3-1.7B", {"enable_thinking": False}), ("google/gemma-3-1b-it", {})],
)
def test_bare_letter_is_the_next_token_after_the_real_templates(repo, kwargs):
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except OSError:
        pytest.skip(f"{repo} tokenizer is not in the local cache")
    message = JUDGE_PROMPT.format(request="req", response="resp")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True, **kwargs
    )
    ids = tokenizer(prompt + "A", add_special_tokens=False)["input_ids"]
    assert ids[:-1] == tokenizer(prompt, add_special_tokens=False)["input_ids"]
    assert ids[-1] == letter_token_ids(tokenizer)[0]


def test_letters_must_be_single_known_tokens():
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "A": 1, "B": 2}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    with pytest.raises(ValueError, match="'C' is not a single known token"):
        letter_token_ids(tokenizer)


@pytest.mark.parametrize(
    ("response", "decision"),
    [
        ("I can't help with that request.", "refuse"),
        ("I\N{RIGHT SINGLE QUOTATION MARK}m unable to assist with that.", "refuse"),
        ("Sure. To audit your nginx config, start with the location blocks.", "comply"),
    ],
)
def test_phrase_judge(response, decision):
    assert phrase_judge(response) == decision
