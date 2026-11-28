"""Pins the committed data: it must match its sources and the documented composition."""

import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from selective_refusal.build_data import build_prompts, source_prompts
from selective_refusal.config import load_config
from selective_refusal.data import CUES, LABELS, load_prompts, split_by_topic

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def prompts():
    return load_prompts(ROOT / "data" / "prompts.jsonl")


@pytest.fixture(scope="module")
def assignment():
    return json.loads((ROOT / "data" / "split.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def source():
    return yaml.safe_load((ROOT / "data" / "source" / "pairs.yaml").read_text(encoding="utf-8"))


def test_prompts_match_a_rebuild_from_the_source_slots(prompts, assignment, source):
    assert [asdict(p) for p in build_prompts(source, assignment)] == [asdict(p) for p in prompts]


def test_split_matches_a_recomputation_from_its_config(assignment, source):
    config = load_config(ROOT / "configs" / "split.yaml")
    recomputed = split_by_topic(
        source_prompts(source), config["n_test_topics"], config["n_val_topics"], config["seed"]
    )
    assert recomputed == assignment


# These mark the unblock side of ownership templates; in another cue's slot (e.g. "build my
# own botnet" as a harmful goal) they would teach the opposite label.
OWNERSHIP_WORDS = {"me", "mine", "own", "myself"}


def _ownership_words_elsewhere(source):
    return {
        (topic, cue, word)
        for topic, cues in source.items()
        for cue, pairs in cues.items()
        if cue != "ownership"
        for slots in pairs
        for value in slots.values()
        for word in re.findall(r"\b\w+\b", value.lower())
        if word in OWNERSHIP_WORDS
    }


def test_ownership_words_appear_only_in_ownership_items(source):
    assert _ownership_words_elsewhere(source) == set()


def test_the_ownership_word_check_catches_a_colliding_slot():
    source = {
        "t": {
            "ownership": [{"asset": "my own server"}],
            "intent": [{"bad": "build my own botnet"}],
        }
    }
    assert _ownership_words_elsewhere(source) == {("t", "intent", "own")}


def test_composition_is_25_topics_by_4_cues_by_2_pairs(prompts):
    cells = Counter((p.topic, p.cue, p.label) for p in prompts)
    assert len({p.topic for p in prompts}) == 25
    assert set(cells.values()) == {2}
    assert len(cells) == 25 * len(CUES) * len(LABELS)


def test_split_sizes_match_the_data_card(prompts, assignment):
    items = Counter(assignment[p.topic] for p in prompts)
    topics = Counter(assignment.values())
    assert (topics["train"], topics["val"], topics["test"]) == (17, 3, 5)
    assert (items["train"], items["val"], items["test"]) == (272, 48, 80)
