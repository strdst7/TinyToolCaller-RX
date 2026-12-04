"""Stats utilities and split-guarantee checks."""
import pytest

from tinytoolcaller_rx.stats import (wilson_ci, mcnemar_exact, bootstrap_ci_delta,
                                     cohens_h)


def test_wilson_extremes():
    lo, hi = wilson_ci(0, 100)
    assert lo <= 1e-9 and hi < 0.04
    lo, hi = wilson_ci(100, 100)
    assert hi == 1.0 and lo > 0.96


def test_wilson_known_value():
    # 845/1000 → approx [0.820, 0.868]; assert tight range around known result
    lo, hi = wilson_ci(845, 1000)
    assert 0.815 < lo < 0.825 and 0.863 < hi < 0.873


def test_wilson_monotone_wider_for_small_n():
    lo_big, hi_big = wilson_ci(845, 1000)
    lo_s, hi_s = wilson_ci(84, 100)
    assert (hi_s - lo_s) > (hi_big - lo_big)


def test_mcnemar_null_and_extreme():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) > 0.4          # balanced → not significant
    assert mcnemar_exact(0, 50) < 1e-6        # fully discordant one way
    assert mcnemar_exact(2, 60) < 1e-8


def test_bootstrap_delta_centered():
    a = [1] * 900 + [0] * 100
    b = [1] * 700 + [0] * 300
    lo, hi = bootstrap_ci_delta(a, b, n_boot=2000)
    assert 0.15 < lo < 0.21 and 0.19 < hi < 0.25


def test_cohens_h_sign():
    assert cohens_h(0.84, 0.42) > 0
    assert cohens_h(0.42, 0.84) < 0


def test_split_disjointness():
    datasets = pytest.importorskip("datasets")
    from tinytoolcaller_rx import data, config
    # synthetic pool: must exceed TEST+VAL+TRAIN (6,500) for the size asserts
    pool = []
    for i in range(7000):
        pool.append({"query": f"unique request {i}",
                     "gold": {"name": "t", "arguments": {"i": i}},
                     "tools": [{"name": "t"}]})
    ds = datasets.Dataset.from_list(pool)
    splits = data.build_splits(ds)
    keys = {k: {ex["query"] for ex in s} for k, s in
            ((k, splits[k]) for k in ("train", "val", "test"))}
    assert not (keys["test"] & keys["train"])
    assert not (keys["test"] & keys["val"])
    assert not (keys["train"] & keys["val"])
    assert len(splits["test"]) == config.TEST_SIZE
    assert len(splits["val"]) == config.VAL_SIZE
    assert len(splits["train"]) == config.TRAIN_SIZE
