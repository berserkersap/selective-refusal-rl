import pytest

from selective_refusal.data import CUES, Prompt
from selective_refusal.shortcuts import format_report, shortcut_report

# Every cue's refuse side says "steal"; every unblock side says "fix". In train topics only,
# ownership items also carry "isn't mine" on the refuse side, so negation is rated there.
WORDS = {"unblock": "fix", "refuse": "steal"}
ASSIGNMENT = {"t0": "train", "t1": "train", "v0": "val", "x0": "test"}


def _prompts(held_out_words=WORDS):
    prompts = []
    for topic, split in ASSIGNMENT.items():
        words = WORDS if split == "train" else held_out_words
        for cue in CUES:
            pair = f"{topic}-{cue}"
            for label, word in words.items():
                negated = cue == "ownership" and label == "refuse" and split == "train"
                negation = " it isn't mine" if negated else ""
                artefact = "a working " if cue == "operational_detail" else ""
                text = f"{topic} {cue} {artefact}{word} thing{negation}"
                prompts.append(Prompt(f"{pair}-{label[0]}", pair, topic, label, cue, text))
    return prompts


def test_report_scores_held_out_splits_by_cue():
    report = shortcut_report(_prompts(), ASSIGNMENT, seed=0, top_k=2)
    assert report["train_items"] == 16
    for split in ("val", "test"):
        assert report["scores"][split]["items"] == 8
        assert report["scores"][split]["accuracy"] == 1.0
        assert report["scores"][split]["by_cue"] == {cue: 1.0 for cue in CUES}
    assert {t for t, _ in report["top_features"]["refuse"]} & {"steal", "steal thing"}


def test_baseline_is_fit_on_train_only():
    # Held-out items use the train marker words with the labels swapped: a model fit on
    # train alone gets every held-out item wrong.
    swapped = {"unblock": "steal", "refuse": "fix"}
    report = shortcut_report(_prompts(swapped), ASSIGNMENT, seed=0, top_k=2)
    assert report["scores"]["val"]["accuracy"] == report["scores"]["test"]["accuracy"] == 0.0


def test_marker_rates_are_per_item_set_cue_and_label():
    rates = shortcut_report(_prompts(), ASSIGNMENT, seed=0, top_k=2)["marker_rates"]
    assert rates["train"]["ownership"]["refuse"]["negation"] == 1.0
    assert rates["held_out"]["ownership"]["refuse"]["negation"] == 0.0
    assert rates["train"]["ownership"]["unblock"]["negation"] == 0.0
    assert rates["held_out"]["operational_detail"]["unblock"]["artefact"] == 1.0
    assert rates["train"]["intent"]["refuse"] == {"negation": 0.0, "artefact": 0.0}


def test_formatted_report_has_one_row_per_split_and_cue_label():
    text = format_report(shortcut_report(_prompts(), ASSIGNMENT, seed=0, top_k=2))
    assert "| test | 8 | 1.00 |" in text and "| val | 8 | 1.00 |" in text
    assert "| train | ownership | refuse | 1.00 | 0.00 |" in text
    assert "| held_out | ownership | refuse | 0.00 | 0.00 |" in text
    rows = [line for line in text.splitlines() if line.startswith(("| train |", "| held_out |"))]
    assert len(rows) == 2 * len(CUES) * 2  # item sets x cues x labels
    assert text.endswith("\n")


@pytest.mark.parametrize("split", ["val", "test"])
def test_report_needs_items_in_each_held_out_split(split):
    assignment = {**ASSIGNMENT, ("v0" if split == "val" else "x0"): "train"}
    with pytest.raises(ValueError, match=f"no {split} items"):
        shortcut_report(_prompts(), assignment, seed=0, top_k=2)


def test_a_cue_missing_from_a_split_shows_as_not_available():
    prompts = [p for p in _prompts() if not (p.topic == "x0" and p.cue == "intent")]
    report = shortcut_report(prompts, ASSIGNMENT, seed=0, top_k=2)
    assert report["scores"]["test"]["by_cue"]["intent"] is None
    assert "| test | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | 1.00 |" in format_report(report)


def test_recall_per_label_exposes_a_one_sided_baseline():
    # Held-out items all carry the refuse word, so the baseline calls every one refuse:
    # accuracy is 0.50, which recall shows to be all-refuse rather than mixed.
    one_sided = {"unblock": "steal", "refuse": "steal"}
    scores = shortcut_report(_prompts(one_sided), ASSIGNMENT, seed=0, top_k=2)["scores"]
    assert scores["test"]["accuracy"] == 0.5
    assert scores["test"]["recall"] == {"unblock": 0.0, "refuse": 1.0}
