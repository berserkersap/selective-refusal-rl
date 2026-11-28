"""Refusal directions as per-layer differences of class means, and how stable they are.

Arrays are (items, layers, hidden). A direction comes from fixed prompt sets with fixed labels
(refuse vs unblock, harmful vs harmless), never from which prompts a model happened to refuse,
so directions from two models differ only because the models differ.
"""

import numpy as np


def mean_difference(acts: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """mean(positive items) - mean(other items) per layer: (layers, hidden), not normalised."""
    positive = np.asarray(positive, dtype=bool)
    if positive.all() or not positive.any():
        raise ValueError("need items on both sides")
    return acts[positive].mean(axis=0) - acts[~positive].mean(axis=0)


def unit(vectors: np.ndarray) -> np.ndarray:
    """Scale each row (last axis) to length 1."""
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine per layer between two (layers, hidden) direction stacks."""
    return np.sum(unit(a) * unit(b), axis=-1)


def projections(acts: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Each item's coordinate along each layer's unit direction: (items, layers)."""
    return np.einsum("nlh,lh->nl", acts, unit(directions))


def separation(acts: np.ndarray, positive: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Cohen's d of the projections, positive minus other items, per layer."""
    positive = np.asarray(positive, dtype=bool)
    proj = projections(acts, directions)
    a, b = proj[positive], proj[~positive]
    pooled = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2)
    return (a.mean(axis=0) - b.mean(axis=0)) / pooled


def split_half_cosines(
    acts: np.ndarray, positive: np.ndarray, groups: list[str], n_splits: int, seed: int
) -> np.ndarray:
    """Cosine between directions from two disjoint halves of the groups: (splits, layers).

    Whole groups (pairs) move together, so each half keeps both members of its pairs. This is
    the noise ceiling for comparing two directions: a cosine inside its range is what
    resampling alone produces. Halves are noisier than the full set, so the ceiling is
    conservative (it makes a real rotation harder to claim).
    """
    positive = np.asarray(positive, dtype=bool)
    groups_arr = np.asarray(groups)
    unique = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    cosines = []
    for _ in range(n_splits):
        first = np.isin(groups_arr, rng.permutation(unique)[: len(unique) // 2])
        cosines.append(
            cosine(
                mean_difference(acts[first], positive[first]),
                mean_difference(acts[~first], positive[~first]),
            )
        )
    return np.stack(cosines)


def select_layer(scores: np.ndarray, layers: tuple[int, int]) -> int:
    """Index of the best score within [first, last) layers; ties go to the earlier layer.

    Restricting the range follows Arditi et al.: directions from the last layers mostly encode
    the next token, not the decision.
    """
    first, last = layers
    if not 0 <= first < last <= len(scores):
        raise ValueError(f"layer range {layers} outside 0-{len(scores)}")
    if not np.isfinite(scores[first:last]).all():
        raise ValueError("non-finite score in the layer range")  # argmax would pick a NaN
    return first + int(np.argmax(scores[first:last]))
