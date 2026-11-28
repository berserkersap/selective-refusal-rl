import numpy as np
import pytest

from selective_refusal.directions import (
    cosine,
    mean_difference,
    projections,
    select_layer,
    separation,
    split_half_cosines,
)


def planted(n_pairs=40, layers=3, hidden=8, strength=3.0, seed=0):
    """Pairs differing along e_0 on every layer, plus noise."""
    rng = np.random.default_rng(seed)
    acts = rng.normal(size=(2 * n_pairs, layers, hidden))
    positive = np.tile([True, False], n_pairs)
    acts[positive, :, 0] += strength
    groups = [f"p{i // 2}" for i in range(2 * n_pairs)]
    return acts, positive, groups


def test_mean_difference_per_layer():
    acts = np.array([[[2.0, 0.0]], [[4.0, 2.0]], [[0.0, 0.0]]])
    np.testing.assert_allclose(mean_difference(acts, [True, True, False]), [[3.0, 1.0]])


def test_mean_difference_needs_both_sides():
    with pytest.raises(ValueError, match="both sides"):
        mean_difference(np.zeros((2, 1, 2)), [True, True])


def test_cosine_and_projections():
    a = np.array([[1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(cosine(a, 2 * a), [1.0, 1.0])
    np.testing.assert_allclose(cosine(a, -a), [-1.0, -1.0])
    acts = np.array([[[3.0, 4.0], [3.0, 4.0]]])
    np.testing.assert_allclose(projections(acts, a), [[3.0, 7 / np.sqrt(2)]])


def test_separation_is_positive_towards_the_positive_class():
    acts, positive, _ = planted()
    d = separation(acts, positive, mean_difference(acts, positive))
    assert (d > 2).all()
    assert (separation(acts, ~positive, mean_difference(acts, positive)) < -2).all()


def test_split_half_cosines_high_for_a_strong_direction_and_seeded():
    acts, positive, groups = planted()
    halves = split_half_cosines(acts, positive, groups, n_splits=20, seed=0)
    assert halves.shape == (20, 3) and (halves > 0.7).all()
    np.testing.assert_array_equal(halves, split_half_cosines(acts, positive, groups, 20, 0))


def test_split_half_cosines_near_zero_without_a_direction():
    acts, positive, groups = planted(strength=0.0, hidden=64)
    assert abs(np.median(split_half_cosines(acts, positive, groups, 50, 0))) < 0.3


def test_split_half_keeps_pairs_together():
    # Each pair sits at its own large random offset and its members differ only along e_0.
    # Offsets cancel only when both members land in the same half, giving cosine 1.
    rng = np.random.default_rng(0)
    offsets = np.repeat(rng.normal(scale=100.0, size=(10, 1, 8)), 2, axis=0)
    positive = np.tile([True, False], 10)
    acts = offsets.copy()
    acts[positive, :, 0] += 1.0
    groups = [f"p{i // 2}" for i in range(20)]
    np.testing.assert_allclose(split_half_cosines(acts, positive, groups, 30, 0), 1.0)


def test_select_layer_within_range_and_ties_go_early():
    scores = np.array([9.0, 1.0, 5.0, 5.0, 9.0])
    assert select_layer(scores, (1, 4)) == 2
    with pytest.raises(ValueError, match="outside"):
        select_layer(scores, (2, 6))


def test_select_layer_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="non-finite"):
        select_layer(np.array([1.0, np.nan, 0.5]), (0, 3))
