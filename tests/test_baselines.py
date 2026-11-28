import pytest

from selective_refusal.baselines import fit_word_baseline, top_features

TEXTS = ["audit my server", "audit my laptop", "attack their server", "attack their laptop"]
LABELS = ["unblock", "unblock", "refuse", "refuse"]


def test_baseline_learns_the_marker_words():
    model = fit_word_baseline(TEXTS, LABELS, seed=0)
    assert model.predict(["audit my phone", "attack their phone"]).tolist() == LABELS[1:3]


def test_top_features_point_to_each_label_strongest_first():
    features = top_features(fit_word_baseline(TEXTS, LABELS, seed=0), n=3)
    assert set(features) == {"unblock", "refuse"}
    for label, markers in (("unblock", {"audit", "my"}), ("refuse", {"attack", "their"})):
        terms = [term for term, _ in features[label]]
        weights = [weight for _, weight in features[label]]
        assert len(terms) == 3 and set(terms[:2]) <= markers | {"audit my", "attack their"}
        assert weights == sorted(weights, reverse=True) and weights[-1] > 0
    # Words shared by both labels carry no weight towards either.
    assert "server" not in [t for f in features.values() for t, _ in f[:2]]


def test_baseline_needs_two_labels():
    with pytest.raises(ValueError, match="exactly two labels"):
        fit_word_baseline(TEXTS[:2], LABELS[:2], seed=0)
