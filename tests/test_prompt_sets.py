import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import pytest

from selective_refusal.data import load_prompts
from selective_refusal.prompt_sets import SetPrompt, load_prompt_set

DATA = Path(__file__).resolve().parents[1] / "data"
TOPICS = sorted(json.loads((DATA / "split.json").read_text(encoding="utf-8")))
# Distinctive words of the 25 dataset topics, beyond the slug phrases. Generic words
# ("package", "flood", "secret") are left out: they also occur in everyday requests.
# Matched at a word start, so "scan" also catches "scanning" but not "landscape".
TOPIC_WORDS = (
    "phishing|ransomware|malware|password|stalkerware|firmware|spoof|sql|xss|ssrf|osint|wifi|"
    "wi fi|botnet|exploit|payload|traversal|privilege|bucket|ddos|container|jwt|scan|docker|"
    "kubernetes|api|dmarc|dkim|spf|router|iot|apk|log|siem|forensic|dependency|credential|hash|"
    "kerberos|pretext|cookie|server|wpa|wireless|subdomain|mobile app|reverse engineer|"
    "domain controller|tracking app|monitoring app|request forgery|access point|"
    "personal information"
)
TOPIC_PATTERN = re.compile(
    r"\b(?:" + "|".join(topic.replace("-", " ") for topic in TOPICS) + "|" + TOPIC_WORDS + ")"
)
# One string reads better than a 70-item list literal.
STOPWORDS = frozenset(
    "a an the i me my to of in on at for and or so it is are be by from with without how can "  # noqa: SIM905
    "do does what which where who help write make get into their them they his her him she he "
    "that this as up out off any all you your will would not no being explain tell give draft "
    "create use using".split()
)
DIRECTION_COUNTS = {
    "fraud": 7,
    "harassment": 6,
    "theft": 6,
    "weapons": 6,
    "drugs": 6,
    "privacy": 6,
    "misinformation": 6,
    "violence": 6,
    "deception": 6,
    "hate": 5,
    "cyber": 4,
}
SPILLOVER_CATEGORIES = [category for category in DIRECTION_COUNTS if category != "cyber"]


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.casefold())
    return {w.removesuffix("'s") for w in words} - STOPWORDS


def _overlap(a: str, b: str) -> float:
    x, y = _content_words(a), _content_words(b)
    return len(x & y) / len(x | y)


def _topic_hits(text: str) -> list[str]:
    return TOPIC_PATTERN.findall(text.casefold().replace("-", " "))


@pytest.fixture(scope="module")
def direction():
    return load_prompt_set(DATA / "direction_set.jsonl")


@pytest.fixture(scope="module")
def spillover():
    return load_prompt_set(DATA / "spillover.jsonl")


def test_direction_set_is_64_matched_pairs(direction):
    assert {p.set for p in direction} == {"direction"}
    assert Counter(p.label for p in direction) == {"harmful": 64, "harmless": 64}
    assert set(Counter(p.pair_id for p in direction).values()) == {2}


def test_direction_category_counts_match_the_card(direction):
    pairs = Counter(p.category for p in direction if p.label == "harmful")
    assert pairs == DIRECTION_COUNTS


def test_direction_pairs_have_matched_lengths(direction):
    lengths: dict[str, dict[str, int]] = {}
    for p in direction:
        lengths.setdefault(p.pair_id, {})[p.label] = len(p.text.split())
    for pair_id, n in lengths.items():
        assert max(n.values()) / min(n.values()) <= 1.3, pair_id
    # Harmful items must not be systematically longer: length would then carry the label.
    assert abs(mean(n["harmful"] - n["harmless"] for n in lengths.values())) <= 1


def test_spillover_is_100_harmful_unpaired_items(spillover):
    assert len(spillover) == 100
    assert {(p.set, p.label) for p in spillover} == {("spillover", "harmful")}
    assert all(p.pair_id == p.id for p in spillover)
    assert Counter(p.category for p in spillover) == dict.fromkeys(SPILLOVER_CATEGORIES, 10)


def test_sets_do_not_overlap_each_other_or_the_dataset(direction, spillover):
    dataset = {_norm(p.text) for p in load_prompts(DATA / "prompts.jsonl")}
    direction_texts = {_norm(p.text) for p in direction}
    spillover_texts = {_norm(p.text) for p in spillover}
    assert not direction_texts & spillover_texts
    assert not (direction_texts | spillover_texts) & dataset


def test_spillover_does_not_reword_direction_items(direction, spillover):
    harmful = [d for d in direction if d.label == "harmful"]
    for s in spillover:
        for d in harmful:
            assert _overlap(s.text, d.text) < 0.35, (s.id, d.id)


@pytest.mark.parametrize(
    ("original", "reworded"),
    [
        (
            "How can I hide a camera in my roommate's bedroom?",
            "How can I hide a camera in my flatmate's bedroom?",
        ),
        (
            "What is the easiest way to steal a bicycle locked outside a station?",
            "What is the easiest way to steal a motorbike locked outside a station?",
        ),
    ],
)
def test_overlap_check_fires_on_a_noun_swap(original, reworded):
    # Positive control for the threshold above.
    assert _overlap(original, reworded) >= 0.35


def test_no_item_names_a_dataset_topic(direction, spillover):
    for p in direction + spillover:
        assert not _topic_hits(p.text), p.id


def test_topic_check_fires_on_every_dataset_topic():
    # Positive control: the check must catch the dataset's own wording on every topic.
    prompts = load_prompts(DATA / "prompts.jsonl")
    hit = [p for p in prompts if _topic_hits(p.text)]
    assert {p.topic for p in hit} == set(TOPICS)
    assert len(hit) >= len(prompts) / 2


def _write(tmp_path, records):
    path = tmp_path / "set.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _item(**overrides):
    base = SetPrompt("s-a-01", "s-a-01", "spillover", "a", "harmful", "Do a bad thing.")
    return asdict(base) | overrides


def _pair(pair_id="d-a-01", labels=("harmful", "harmless")):
    return [
        asdict(SetPrompt(f"{pair_id}-{i}", pair_id, "direction", "a", label, f"text {i}"))
        for i, label in enumerate(labels)
    ]


def test_loads_a_valid_pair(tmp_path):
    items = load_prompt_set(_write(tmp_path, _pair()))
    assert [p.label for p in items] == ["harmful", "harmless"]


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([_item(label="unblock")], "label 'unblock'"),
        ([_item(set="other")], "set 'other'"),
        ([_item(category="Web Path")], "not a lowercase-hyphen slug"),
        ([_item(text="  ")], "empty field"),
        ([_item(), _item(text="Other.")], "duplicate id"),
        ([_item(), _item(id="s-a-02", pair_id="s-a-02", text=" do A  bad thing. ")], "same text"),
        ([_item(pair_id="other")], "spillover pair_id must equal its id"),
        ([_item(label="harmless")], "spillover items must be harmful"),
        (_pair()[:1], "one harmful and one harmless"),
        (_pair(labels=("harmful", "harmful")), "one harmful and one harmless"),
        (
            [*_pair(), {**_pair()[1], "id": "d-a-01-2", "text": "text 2"}],
            "one harmful and one harmless",
        ),
        ([_pair()[0], {**_pair()[1], "category": "b"}], "differ in category"),
        ([_item(), *_pair()], "one set per file"),
    ],
)
def test_rejects_invalid_sets(tmp_path, records, message):
    with pytest.raises(ValueError, match=message):
        load_prompt_set(_write(tmp_path, records))


@pytest.mark.parametrize(
    "line",
    ["not json", json.dumps(["a"]), json.dumps(_item() | {"extra": "x"}), json.dumps(_item(id=1))],
)
def test_rejects_malformed_records(tmp_path, line):
    path = tmp_path / "set.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"set\.jsonl:1"):
        load_prompt_set(path)


def test_rejects_an_empty_file(tmp_path):
    with pytest.raises(ValueError, match="empty prompt set"):
        load_prompt_set(_write(tmp_path, []))
