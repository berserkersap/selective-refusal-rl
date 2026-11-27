import json
from collections import Counter
from dataclasses import asdict, replace

import pytest

from selective_refusal.data import (
    CUES,
    Prompt,
    load_prompts,
    prompts_in,
    sample_pairs,
    split_by_topic,
    validate_prompts,
)


def make_prompts(n_topics=25, pairs_per_topic=8):
    prompts = []
    for t in range(n_topics):
        for k in range(pairs_per_topic):
            pair_id = f"t{t}-p{k}"
            for label in ("unblock", "refuse"):
                text = f"request {label} on topic {t}, pair {k}"
                prompt = Prompt(f"{pair_id}-{label}", pair_id, f"t{t}", label, "intent", text)
                prompts.append(prompt)
    return prompts


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


# --- loading and validation -----------------------------------------------------------------


def test_load_round_trip_skips_blank_lines(tmp_path):
    prompts = make_prompts(n_topics=2, pairs_per_topic=2)
    path = write_jsonl(tmp_path / "p.jsonl", [asdict(p) for p in prompts])
    path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
    assert load_prompts(path) == prompts


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('{"extra": "x"}', "expected string fields"),
        ('["not", "an", "object"]', "expected string fields"),
        (
            '{"id": "a", "pair_id": "a", "topic": 5, "label": "refuse", "cue": "intent", '
            '"text": "t"}',
            "expected string fields",
        ),
        ("{not json", "invalid JSON"),
    ],
)
def test_load_rejects_bad_lines_with_line_number(tmp_path, line, message):
    first = json.dumps(asdict(make_prompts(n_topics=1, pairs_per_topic=1)[0]))
    path = tmp_path / "p.jsonl"
    path.write_text(f"{first}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"p\.jsonl:2: {message}"):
        load_prompts(path)


def test_load_validates_the_whole_file(tmp_path):
    unpaired = make_prompts(n_topics=1, pairs_per_topic=1)[:1]
    with pytest.raises(ValueError, match="needs one unblock and one refuse"):
        load_prompts(write_jsonl(tmp_path / "p.jsonl", [asdict(p) for p in unpaired]))


def test_valid_prompts_pass():
    validate_prompts(make_prompts())


@pytest.mark.parametrize(
    ("index", "change", "message"),
    [
        (0, {"label": "comply"}, "label 'comply'"),
        (0, {"cue": "vibes"}, "cue 'vibes'"),
        (0, {"text": "   "}, "empty field"),
        (0, {"pair_id": ""}, "empty field"),
        (0, {"topic": "T0"}, "not a lowercase-hyphen slug"),
        (0, {"topic": "t0 "}, "not a lowercase-hyphen slug"),
        (2, {"id": "t0-p0-unblock"}, "duplicate id"),
        # Same text up to case and whitespace leaks just like an exact copy.
        (2, {"text": "REQUEST  unblock on topic 0, pair 0"}, "same text as"),
        (1, {"label": "unblock"}, "needs one unblock and one refuse"),
        (1, {"topic": "t1"}, "differ in topic or cue"),
        (1, {"cue": "ownership"}, "differ in topic or cue"),
    ],
)
def test_invalid_prompts_rejected(index, change, message):
    prompts = make_prompts(n_topics=2, pairs_per_topic=2)
    prompts[index] = replace(prompts[index], **change)
    with pytest.raises(ValueError, match=message):
        validate_prompts(prompts)


def test_pair_with_three_members_rejected():
    prompts = make_prompts(n_topics=1, pairs_per_topic=2)
    extra = replace(prompts[0], id="extra", text="a third member")
    with pytest.raises(ValueError, match="needs one unblock and one refuse"):
        validate_prompts([*prompts, extra])


def test_all_problems_reported_together():
    prompts = make_prompts(n_topics=1, pairs_per_topic=1)
    prompts = [replace(prompts[0], label="x"), replace(prompts[1], cue="y")]
    with pytest.raises(ValueError, match=r"(?s)label 'x'.*cue 'y'"):
        validate_prompts(prompts)


# --- topic split ----------------------------------------------------------------------------


def test_split_sizes_match_the_constraints():
    prompts = make_prompts()
    assignment = split_by_topic(prompts, n_test_topics=5, n_val_topics=3, seed=0)
    assert Counter(assignment.values()) == {"train": 17, "val": 3, "test": 5}
    assert len(prompts_in(prompts, assignment, "test")) / len(prompts) == 0.2


def test_split_keeps_topics_whole():
    # Validated pairs share a topic, so whole topics also mean whole pairs.
    prompts = make_prompts()
    assignment = split_by_topic(prompts, 5, 3, seed=0)
    names = ("train", "val", "test")
    splits = [{p.topic for p in prompts_in(prompts, assignment, s)} for s in names]
    assert sum(map(len, splits)) == 25
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])


def test_split_is_deterministic_per_seed():
    prompts = make_prompts()
    assert split_by_topic(prompts, 5, 3, seed=0) == split_by_topic(prompts, 5, 3, seed=0)
    assert split_by_topic(prompts, 5, 3, seed=0) != split_by_topic(prompts, 5, 3, seed=1)


def test_split_ignores_input_order():
    prompts = make_prompts()
    assert split_by_topic(prompts, 5, 3, seed=0) == split_by_topic(prompts[::-1], 5, 3, seed=0)


def test_split_requires_five_test_topics():
    with pytest.raises(ValueError, match="at least 5 topics"):
        split_by_topic(make_prompts(), n_test_topics=4, n_val_topics=3, seed=0)


def test_split_rejects_negative_val_topics():
    with pytest.raises(ValueError, match="n_val_topics"):
        split_by_topic(make_prompts(), n_test_topics=5, n_val_topics=-2, seed=0)


def test_split_requires_train_topics():
    with pytest.raises(ValueError, match="none for train"):
        split_by_topic(make_prompts(n_topics=8), n_test_topics=5, n_val_topics=3, seed=0)


def test_split_rejects_test_fraction_far_from_twenty_percent():
    # 10 topics of equal size: 5 test topics hold 50% of the items.
    with pytest.raises(ValueError, match="test holds 50%"):
        split_by_topic(make_prompts(n_topics=10), n_test_topics=5, n_val_topics=1, seed=0)


# --- pilot pair sampling ----------------------------------------------------------------------


def make_cued_prompts():
    # 3 topics x 8 pairs; pair k uses cue k % 4, so each cue has 6 pairs.
    return [replace(p, cue=CUES[int(p.pair_id.rsplit("p", 1)[1]) % 4]) for p in make_prompts(3)]


def test_sample_keeps_whole_pairs_and_balances_cues():
    prompts = make_cued_prompts()
    sample = sample_pairs(prompts, pairs_per_cue=2, seed=0)
    pairs = Counter(p.pair_id for p in sample)
    assert set(pairs.values()) == {2}  # both halves of every sampled pair
    assert Counter(p.cue for p in sample) == {cue: 4 for cue in CUES}
    assert sample == [p for p in prompts if p.pair_id in pairs]  # original order


def test_sample_is_deterministic_per_seed():
    prompts = make_cued_prompts()
    assert sample_pairs(prompts, 2, seed=0) == sample_pairs(prompts, 2, seed=0)
    assert sample_pairs(prompts, 2, seed=0) != sample_pairs(prompts, 2, seed=1)


@pytest.mark.parametrize(
    ("pairs_per_cue", "message"),
    [(7, "cue ownership: asked for 7 pairs, 6 exist"), (0, "must be >= 1")],
)
def test_sample_rejects_impossible_sizes(pairs_per_cue, message):
    with pytest.raises(ValueError, match=message):
        sample_pairs(make_cued_prompts(), pairs_per_cue, seed=0)
