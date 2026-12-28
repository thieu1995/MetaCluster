"""Structural search over feature subsets and cluster representatives."""

from numbers import Integral

import numpy as np
from mealpy import BinaryVar, FloatVar, IntegerVar
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

from metacluster.mha_cluster import MhaClusteringTuner, _BaseSearch
from metacluster.utils import cluster
from metacluster.utils import mealpy_util as mu
from metacluster.utils.data_loader import Data
from metacluster.utils.mealpy_util import EstimatorProblem


class _FeatureProblem(EstimatorProblem):
    def fit_candidate(self, solution):
        params = self.decode_solution(solution)
        columns = np.flatnonzero(params.pop("feature_mask"))
        selector = ColumnTransformer([("features", "passthrough", columns)])
        model = make_pipeline(selector, clone(self.estimator).set_params(**params))
        return model, model.fit_predict(self.X)

    def obj_func(self, solution):
        if not np.any(self.decode_solution(solution)["feature_mask"]):
            return self.penalty
        # Always score in the same original feature space, even for different masks.
        return super().obj_func(solution)


class MhaFeatureSelectionTuner(MhaClusteringTuner):
    """Jointly select columns and tune a clusterer, defaulting to KMeans and SI.

    The default search varies K. Pass mealpy_bound for other model parameters.
    A nonempty binary mask is learned automatically. The fitted pipeline accepts
    full-width input and applies the same column selection to future rows.
    """

    estimator_class = KMeans
    problem_class = _FeatureProblem

    def _default_bounds(self, X, max_clusters):
        for name in ("n_clusters", "n_components"):
            if name in self.estimator.get_params():
                return [IntegerVar(lb=2, ub=max_clusters, name=name)]
        raise ValueError("Provide mealpy_bound for an estimator without a cluster count.")

    def _bounds(self, X, mealpy_bound, max_clusters):
        bounds = super()._bounds(X, mealpy_bound, max_clusters)
        return bounds + [BinaryVar(n_vars=X.shape[1], name="feature_mask")]

    @property
    def selected_features_(self):
        """Indices of the columns retained by the best pipeline."""
        if self.best_estimator is None:
            raise ValueError("Call fit before accessing selected_features_.")
        return np.flatnonzero(self.best_parameters["feature_mask"])


class _MedoidProblem(mu.ClusteringProblem):
    """Select the K highest-ranked unique training samples without replacement."""

    def __init__(self, X, k, obj, metric, verbose):
        self.X, self.k, self.obj_name, self.metric = X, k, obj, metric
        self.rows = np.unique(X, axis=0, return_index=True)[1]
        if len(self.rows) < k:
            raise ValueError("n_clusters exceeds the number of distinct training rows.")
        ranks = FloatVar(lb=np.zeros(len(self.rows)), ub=np.ones(len(self.rows)), name="ranks")
        direction = "min" if obj == "inertia" else cluster.check_metric(obj)
        super().__init__(ranks, direction, log_to="console" if verbose else None)

    def medoids(self, solution):
        return self.rows[np.argsort(-solution, kind="stable")[: self.k]]

    def obj_func(self, solution):
        distances = cdist(self.X, self.X[self.medoids(solution)], metric=self.metric)
        if self.obj_name == "inertia":
            return distances.min(axis=1).sum()
        return self.score_partition(self.X, distances.argmin(axis=1))


class MhaKMedoidsClustering(_BaseSearch):
    """Learn K distinct training exemplars, minimizing total unsquared distance.

    Pass an internal PerMetrics name as obj to optimize a partition score instead.
    The metric parameter controls assignments and inertia, not PerMetrics definitions.
    """

    SUPPORT = {**_BaseSearch.SUPPORT, "obj": {"inertia": "min", **cluster.INTERNAL}}
    default_objective = "inertia"

    def fit(
        self,
        X,
        n_clusters=2,
        metric="euclidean",
        obj="inertia",
        verbose=True,
        mode="single",
        n_workers=None,
        termination=None,
    ):
        """Learn representatives using Euclidean or Manhattan distances."""
        if isinstance(X, Data):
            X = X.training_data().X
        X = mu.features(X, min_samples=3)
        if not isinstance(n_clusters, Integral) or not 2 <= n_clusters < len(X):
            raise ValueError("n_clusters must be between 2 and n_samples - 1.")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("Use euclidean or manhattan for metric.")
        distance = "cityblock" if metric == "manhattan" else metric
        problem = _MedoidProblem(X, n_clusters, obj, distance, verbose)
        solution = self._solve(problem, mode, n_workers, termination)
        self.metric_ = distance
        self.medoid_indices_ = problem.medoids(solution)
        self.cluster_centers_ = X[self.medoid_indices_]
        distances = self.transform(X)
        self.labels_ = distances.argmin(axis=1)
        self.inertia_ = float(distances.min(axis=1).sum())
        return self

    def transform(self, X):
        """Return one distance to each medoid per input sample."""
        if self.best_agent is None:
            raise ValueError("Call fit before transform.")
        return cdist(
            mu.features(X, self.cluster_centers_.shape[1]), self.cluster_centers_, metric=self.metric_
        )

    def predict(self, X):
        """Assign new samples to the closest learned training exemplar."""
        return self.transform(X).argmin(axis=1)

    def fit_predict(self, X, **kwargs):
        return self.fit(X, **kwargs).labels_
