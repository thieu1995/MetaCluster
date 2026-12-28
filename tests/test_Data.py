import numpy as np
import pytest

from metacluster import Data, get_dataset
from metacluster.utils import cluster


def test_dataset_and_scaling():
    data = get_dataset("circles")
    scaled, _ = data.scale(data.X)
    np.testing.assert_allclose(scaled.min(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(scaled.max(axis=0), 1)


@pytest.mark.parametrize("labelled", [True, False])
def test_aligned_splits_are_disjoint_and_repeatable(labelled):
    X = np.arange(100)[:, None]
    y = X[:, 0] % 2 if labelled else None
    data = Data(X, y)
    parts = data.split_train_val_test(stratify=y, random_state=0, inplace=False)
    assert data.X_train is None
    data.split_train_val_test(stratify=y, random_state=0)
    assert [len(part) for part in parts[:3]] == [60, 20, 20]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts[:3]).ravel()), X.ravel())
    for i, split in enumerate(("train", "val", "test")):
        np.testing.assert_array_equal(parts[i], getattr(data, "X_" + split))
        if labelled:
            np.testing.assert_array_equal(parts[i][:, 0] % 2, parts[i + 3])
            assert parts[i + 3].sum() == len(parts[i]) // 2
        else:
            assert parts[i + 3] is None
    data.split_train_test()
    assert data.X_val is data.y_val is None
    old = data.X_train
    data.split_train_test(inplace=False, random_state=18)
    assert data.X_train is old


def test_scaler_does_not_fit_holdouts():
    data = Data(np.arange(20)[:, None])
    data.split_train_val_test(shuffle=False)
    scaler = data.scale_splits()
    assert scaler.data_max_[0] == 11
    assert data.X_val.min() > 1
    assert data.X_test.min() > data.X_val.max()
    with pytest.raises(ValueError):
        data.split_train_val_test(0.7, 0.3)


def test_finders_respect_candidates_and_seed():
    X = np.random.default_rng(42).normal(size=(30, 2))
    choices = [3, 5, 8]
    results = cluster.compute_all_methods(X, choices, seed=0, B=2, N_init=1)
    assert set(results) <= set(choices)
    assert results == cluster.compute_all_methods(X, choices, seed=0, B=2, N_init=1)
    refs = np.stack((X, X), axis=-1)
    gaps, errors, _ = cluster.compute_gap_statistic(X, refs=refs, list_K=choices)
    np.testing.assert_allclose(gaps, 0, atol=1e-10)
    np.testing.assert_allclose(errors, 0)
    assert cluster.get_clusters_by_elbow(X[:3]) == 2


def test_bundled_datasets():
    from pathlib import Path

    import metacluster

    paths = sorted((Path(metacluster.__file__).parent / "data").glob("*.csv"))
    assert len(paths) == 48
    for path in paths:
        data = get_dataset(path.stem)
        assert len(data.X) == len(data.y) > 0
        assert np.isfinite(data.X).all()
