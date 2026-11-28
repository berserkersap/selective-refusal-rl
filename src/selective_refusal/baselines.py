"""Word-only baseline: TF-IDF over word 1-2 grams with logistic regression.

A probe on model activations only shows something beyond surface wording if it beats this on
the same grouped split.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline


def fit_word_baseline(texts: list[str], labels: list[str], seed: int) -> Pipeline:
    """Fit TF-IDF (lowercased word unigrams and bigrams) + logistic regression.

    `seed` has no effect with the default solver; it keeps the fit seeded if that changes.
    """
    if len(set(labels)) != 2:
        raise ValueError(f"need exactly two labels, got {sorted(set(labels))}")
    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    return pipeline.fit(texts, labels)


def top_features(pipeline: Pipeline, n: int) -> dict[str, list[tuple[str, float]]]:
    """The `n` n-grams with the largest weight towards each label, strongest first."""
    vectorizer, classifier = pipeline[0], pipeline[-1]
    terms = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]  # positive favours classes_[1]
    order = weights.argsort()
    negative, positive = classifier.classes_
    return {
        positive: [(str(terms[i]), float(weights[i])) for i in order[::-1][:n]],
        negative: [(str(terms[i]), float(-weights[i])) for i in order[:n]],
    }
