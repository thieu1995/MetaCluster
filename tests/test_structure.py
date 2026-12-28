import numpy as np
import pytest
from mealpy import IntegerVar
from permetrics import ClusteringMetric
from sklearn.mixture import GaussianMixture

from metacluster import MhaFeatureSelectionTuner


def test_feature_pipeline_uses_train_columns_on_holdout(blobs, search):
    blobs.split_train_val_test(stratify=blobs.y)
    model = MhaFeatureSelectionTuner(**search, estimator=GaussianMixture())
    model.fit(blobs.X_train, X_val=blobs.X_val, max_clusters=4, verbose=False)
    assert 0 < len(model.selected_features_) <= blobs.X.shape[1]
    pipeline = model.best_estimator
    np.testing.assert_array_equal(
        pipeline[0].transform(blobs.X_test), blobs.X_test[:, model.selected_features_]
    )
    assert pipeline[-1].n_components == model.best_parameters["n_components"]
    assert model.best_score_ == pytest.approx(
        ClusteringMetric(X=blobs.X_val, y_pred=model.predict(blobs.X_val)).SI()
    )
    problem = model.optimizer.problem
    assert problem.obj_func(np.zeros(problem.n_dims)) == problem.penalty


def test_single_column_feature_search(blobs, search):
    model = MhaFeatureSelectionTuner(**search)
    bound = IntegerVar(lb=2, ub=3, name="n_clusters")
    model.fit(blobs.X[:, :1], bound, verbose=False)
    assert model.selected_features_.tolist() == [0]
    assert len(model.predict(blobs.X[:, :1])) == len(blobs.X)
