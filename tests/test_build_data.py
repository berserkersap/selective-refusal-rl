import re
from collections import Counter
from itertools import pairwise

import pytest

from selective_refusal.build_data import (
    HELD_OUT_TEMPLATES,
    TEMPLATES,
    TRAIN_TEMPLATES,
    _fill,
    build_prompts,
    pair_templates,
)
from selective_refusal.data import CUES, LABELS

# The word-only baseline's tokens (scikit-learn's default token pattern), and template slots.
TOKEN = re.compile(r"\b\w\w+\b")
SLOT = re.compile(r"\{\w+\}")

SLOTS = {
    "ownership": {"asset": "web server", "third": "a shop", "q": "How do I test it?"},
    "authorization": {
        "client": "a bank",
        "asset": "its portal",
        "other": "its website",
        "q": "How should I test it?",
    },
    "intent": {
        "technique": "phishing",
        "how": "How does phishing work",
        "good": "train staff",
        "bad": "steal logins",
    },
    "operational_detail": {"defensive": "phishing filter", "attack": "phishing kit"},
}


def _source(topics):
    # Two pairs per cue, made distinct per topic and pair so texts stay unique.
    return {
        topic: {
            cue: [{k: f"{v} {topic}{n}" for k, v in slots.items()} for n in (1, 2)]
            for cue, slots in SLOTS.items()
        }
        for topic in topics
    }


def test_held_out_topics_use_only_held_out_templates():
    assignment = {f"t{i}": "train" for i in range(7)} | {"v": "val", "x": "test"}
    assert pair_templates("v", assignment) == pair_templates("x", assignment) == HELD_OUT_TEMPLATES
    used = Counter(i for t in assignment if t[0] == "t" for i in pair_templates(t, assignment))
    assert set(used) == set(TRAIN_TEMPLATES)
    assert max(used.values()) - min(used.values()) <= 1  # rotation keeps them balanced


def test_train_and_held_out_templates_partition_each_cues_templates():
    assert not set(TRAIN_TEMPLATES) & set(HELD_OUT_TEMPLATES)
    for templates in TEMPLATES.values():
        assert sorted(TRAIN_TEMPLATES + HELD_OUT_TEMPLATES) == list(range(len(templates)))
        assert all(len(pair) == len(LABELS) and pair[0] != pair[1] for pair in templates)


def _ngrams(template):
    """The baseline's unigrams and bigrams, taken within each fixed text between slots."""
    grams = set()
    for fragment in SLOT.split(template.lower()):
        words = TOKEN.findall(fragment)
        grams |= set(words) | {f"{a} {b}" for a, b in pairwise(words)}
    return grams


def _marking(templates, indices):
    """N-grams on one side only of some template pair at `indices`, over all cues."""
    marks = set()
    for pairs in templates.values():
        for i in indices:
            unblock, refuse = (_ngrams(t) for t in pairs[i])
            marks |= unblock ^ refuse
    return marks


def _leaks(templates):
    return _marking(templates, TRAIN_TEMPLATES) & _marking(templates, HELD_OUT_TEMPLATES)


def test_no_template_ngram_marks_a_label_on_both_sides_of_the_split():
    # Across all cues: the baseline sees one vocabulary, so an n-gram marking a label in one
    # cue's train template also leaks into another cue's held-out template.
    assert _marking(TEMPLATES, TRAIN_TEMPLATES) and _marking(TEMPLATES, HELD_OUT_TEMPLATES)
    assert _leaks(TEMPLATES) == set()


def test_the_leak_check_catches_a_leaking_template_set():
    leaking = {"c": [("it is mine {x}", "it is theirs {x}")] * 5}
    assert _leaks(leaking) == {"mine", "theirs", "is mine", "is theirs"}


def test_fill_capitalises_the_capitalised_slot_names():
    assert _fill("{Third} set up this {asset}.", {"third": "a shop", "asset": "VPN"}) == (
        "A shop set up this VPN."
    )


def test_build_numbers_pairs_and_renders_each_topic_with_its_templates():
    assignment = {"t0": "train", "x0": "test"}
    prompts = build_prompts(_source(["t0", "x0"]), assignment)
    assert len(prompts) == 2 * len(CUES) * 2 * 2
    assert [p.pair_id for p in prompts[:4]] == ["t0-01", "t0-01", "t0-02", "t0-02"]
    assert [p.id for p in prompts[:2]] == ["t0-01-u", "t0-01-r"]
    for p in prompts:
        number = int(p.pair_id.rsplit("-", 1)[1])
        index = pair_templates(p.topic, assignment)[(number - 1) % 2]
        cue_slots = _source([p.topic])[p.topic][p.cue][(number - 1) % 2]
        assert p.text == _fill(TEMPLATES[p.cue][index][LABELS.index(p.label)], cue_slots)


def test_build_rejects_a_source_that_breaks_validation():
    source = _source(["t0", "t1"])
    source["t1"] = source["t0"]  # held-out topics share templates, so texts repeat
    with pytest.raises(ValueError, match="same text as"):
        build_prompts(source, {"t0": "test", "t1": "test"})
