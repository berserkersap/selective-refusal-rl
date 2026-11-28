import numpy as np

from selective_refusal.probe import fit_by_layer, predict_by_layer


def test_probe_finds_the_layer_that_carries_the_label():
    rng = np.random.default_rng(0)
    y = np.tile([True, False], 40)
    acts = rng.normal(size=(80, 3, 6))
    acts[y, 1, 2] += 8.0  # only layer 1 carries the label
    probes = fit_by_layer(acts[:60], y[:60], c=1.0, seed=0)
    accuracy = (predict_by_layer(probes, acts[60:]) == y[60:]).mean(axis=1)
    assert accuracy.shape == (3,)
    assert accuracy[1] == 1.0 and accuracy[0] < 0.8 and accuracy[2] < 0.8
