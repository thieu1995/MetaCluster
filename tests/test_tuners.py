import numpy as np
import pytest
from mealpy import IntegerVar
from permetrics import ClusteringMetric
from sklearn.cluster import KMeans, MiniBatchKMeans

from metacluster import MhaClusteringTuner, MhaKMeansTuner
from tests.conftest import MODES


def test_generic_validation_and_refit(blobs, search):
    blobs.split_train_val_test(stratify=blobs.y)
    original = MiniBatchKMeans(batch_size=12, n_init="auto")
    model = MhaClusteringTuner(**search, estimator=original)
    bound = IntegerVar(lb=2, ub=4, name="n_clusters")
    model.fit(blobs.X_train, bound, X_val=blobs.X_val, verbose=False)
    assert not hasattr(original, "labels_")
    assert model.best_estimator.random_state == 0
    assert len(model.labels_) == len(blobs.X_train)
    labels = model.predict(blobs.X_val)
    assert model.best_score_ == pytest.approx(ClusteringMetric(X=blobs.X_val, y_pred=labels).SI())
    assert len(model.predict(blobs.X_test)) == len(blobs.X_test)


@pytest.mark.parametrize("mode,workers", MODES)
def test_kmeans_api_and_repeatability(blobs, search, mode, workers):
    model = MhaKMeansTuner(**search)
    options = dict(max_clusters=4, verbose=False, mode=mode, n_workers=workers)
    labels = model.fit_predict(blobs.X, **options)
    params = model.best_parameters.copy()
    assert model.obj == "SSEI"
    assert 2 <= params["n_clusters"] <= 4
    np.testing.assert_array_equal(model.predict(blobs.X), labels)
    np.testing.assert_array_equal(model.fit_predict(blobs.X, **options), labels)
    assert params == model.best_parameters


def test_bound_errors(blobs, search):
    model = MhaClusteringTuner(**search, estimator=KMeans(n_init="auto"))
    with pytest.raises(ValueError, match="mealpy_bound"):
        model.fit(blobs.X)
    with pytest.raises(ValueError, match="Unknown estimator"):
        model.fit(blobs.X, IntegerVar(name="wrong"))
    with pytest.raises(ValueError, match="reference labels"):
        MhaKMeansTuner(**search).fit(blobs.X, obj="MIS")
    with pytest.raises(ValueError, match="No valid clustering"):
        model.fit(blobs.X, IntegerVar(lb=1, ub=1, name="n_clusters"), verbose=False)


def test_estimator_random_state_and_numpy_state(blobs, search):
    initial = np.random.get_state()
    tuner = MhaClusteringTuner(**search, estimator=KMeans(n_init="auto", random_state=71))
    tuner.fit(blobs.X, IntegerVar(lb=2, ub=4, name="n_clusters"), verbose=False)
    assert tuner.best_estimator.random_state == 71
    current = np.random.get_state()
    np.testing.assert_array_equal(initial[1], current[1])
    assert initial[2:] == current[2:]
