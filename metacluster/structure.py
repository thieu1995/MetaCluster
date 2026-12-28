"""Structural search over feature subsets and cluster representatives."""

import numpy as np
from mealpy import BinaryVar, IntegerVar
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

from metacluster.mha_cluster import MhaClusteringTuner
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
