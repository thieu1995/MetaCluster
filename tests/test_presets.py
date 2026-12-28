import numpy as np
import pytest
from permetrics import ClusteringMetric

from metacluster import MhaMiniBatchKMeansTuner, MhaGaussianMixtureTuner


@pytest.mark.parametrize("tuner,key", [(MhaGaussianMixtureTuner, "n_components"), (MhaMiniBatchKMeansTuner, "n_clusters")])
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
