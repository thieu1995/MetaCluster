import numpy as np
import pytest
from mealpy import IntegerVar
from permetrics import ClusteringMetric
from sklearn.cluster import DBSCAN

from metacluster import (
    MhaAgglomerativeClusteringTuner,
    MhaDBSCANTuner,
    MhaGaussianMixtureTuner,
    MhaMiniBatchKMeansTuner,
    MhaSpectralClusteringTuner,
)


@pytest.mark.parametrize(
    "tuner,key", [(MhaGaussianMixtureTuner, "n_components"), (MhaMiniBatchKMeansTuner, "n_clusters")]
)
def test_predictive_presets(tuner, key, blobs, search):
    blobs.split_train_val_test(stratify=blobs.y)
    model = tuner(**search)
    model.fit(blobs.X_train, X_val=blobs.X_val, max_clusters=4, verbose=False)
    assert 2 <= model.best_parameters[key] <= 4
    assert len(model.labels_) == len(blobs.X_train)
    predicted = model.predict(blobs.X_val)
    assert model.best_score_ == pytest.approx(ClusteringMetric(X=blobs.X_val, y_pred=predicted).SI())
    labels = model.labels_.copy()
    model.fit(blobs.X_train, X_val=blobs.X_val, max_clusters=4, verbose=False)
    np.testing.assert_array_equal(labels, model.labels_)


@pytest.mark.parametrize(
    "tuner", [MhaAgglomerativeClusteringTuner, MhaDBSCANTuner, MhaSpectralClusteringTuner]
)
def test_transductive_presets(tuner, blobs, search):
    model = tuner(**search)
    labels = model.fit_predict(blobs.X, max_clusters=4, verbose=False)
    assert len(labels) == len(blobs.X)
    assert np.unique(labels[labels != -1]).size >= 2
    assert np.isfinite(model.best_score_)
    with pytest.raises(NotImplementedError, match="labels_"):
        model.predict(blobs.X)
    with pytest.raises(ValueError, match="predict"):
        model.fit(blobs.X, X_val=blobs.X)


def test_dbscan_rejects_all_noise_and_one_cluster(blobs, search):

    for samples in (1, 100):
        model = MhaDBSCANTuner(**search, estimator=DBSCAN(eps=1000))
        bound = IntegerVar(lb=samples, ub=samples, name="min_samples")
        with pytest.raises(ValueError, match="No valid clustering"):
            model.fit(blobs.X, bound, verbose=False)
