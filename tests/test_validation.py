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


def test_cv_data_keeps_outer_holdouts_separate(blobs, search):
    blobs.split_train_val_test(stratify=blobs.y)
    model = MhaCVClusteringTuner(**search, cv=3)
    model.fit(blobs, max_clusters=4, verbose=False)
    assert model.selection_ == "cv"
    score = model.best_score_
    blobs.X_val[:] = 1e5
    blobs.X_test[:] = -1e5
    model.fit(blobs, max_clusters=4, verbose=False)
    assert model.best_score_ == pytest.approx(score)
    np.testing.assert_allclose(model.best_estimator[0].mean_, blobs.X_train.mean(axis=0))
    blobs.scale_splits()
    with pytest.raises(ValueError, match="unscaled"):
        model.fit(blobs, verbose=False)
