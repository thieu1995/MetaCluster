import numpy as np
import pytest
from mealpy import IntegerVar
from permetrics import ClusteringMetric
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from metacluster import MhaCVClusteringTuner


def test_cv_matches_independent_fold_scores_and_refit(blobs, search):
    blobs.split_train_test(random_state=0)
    X = blobs.X_train
    tuner = MhaCVClusteringTuner(**search, estimator=GaussianMixture(), cv=3)
    tuner.fit(X, IntegerVar(lb=2, ub=4, name="n_components"), verbose=False)
    scores = []
    for train, val in KFold(3, shuffle=True, random_state=0).split(X):
        scaler = StandardScaler().fit(X[train])
        model = GaussianMixture(random_state=0, **tuner.best_parameters).fit(scaler.transform(X[train]))
        valid = scaler.transform(X[val])
        scores.append(ClusteringMetric(X=valid, y_pred=model.predict(valid)).SI())
    assert tuner.best_score_ == pytest.approx(np.mean(scores))
    np.testing.assert_allclose(tuner.best_estimator[0].mean_, X.mean(axis=0))
    assert len(tuner.predict(blobs.X_test)) == len(blobs.X_test)


def test_cv_rejects_ambiguous_validation(blobs, search):
    with pytest.raises(ValueError, match="predict"):
        MhaCVClusteringTuner(**search, estimator=DBSCAN())
    with pytest.raises(ValueError, match="X_val"):
        MhaCVClusteringTuner(**search).fit(blobs.X, X_val=blobs.X)
    with pytest.raises(ValueError, match="three"):
        MhaCVClusteringTuner(**search).fit(blobs.X[:6])
