"""Preset scikit-learn clustering search spaces."""

from mealpy import IntegerVar, StringVar
from sklearn.mixture import GaussianMixture

from metacluster.mha_cluster import MhaClusteringTuner


class MhaGaussianMixtureTuner(MhaClusteringTuner):
    """Tune the number of mixture components and covariance structure."""

    estimator_class = GaussianMixture

    def _default_bounds(self, X, max_clusters):
        return [
            IntegerVar(lb=2, ub=max_clusters, name="n_components"),
            StringVar(valid_sets=("full", "tied", "diag", "spherical"), name="covariance_type"),
        ]
