"""Preset scikit-learn clustering search spaces."""

from mealpy import FloatVar, IntegerVar, StringVar
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans, SpectralClustering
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


class MhaMiniBatchKMeansTuner(MhaClusteringTuner):
    """Tune K, initialization and mini-batch size."""

    estimator_class = MiniBatchKMeans

    def _default_bounds(self, X, max_clusters):
        return [
            IntegerVar(lb=2, ub=max_clusters, name="n_clusters"),
            IntegerVar(lb=max_clusters, ub=min(len(X), max(max_clusters, 1024)), name="batch_size"),
            StringVar(valid_sets=("random", "k-means++"), name="init"),
        ]


class MhaAgglomerativeClusteringTuner(MhaClusteringTuner):
    """Tune K and linkage for Euclidean hierarchical clustering."""

    estimator_class = AgglomerativeClustering

    def _default_bounds(self, X, max_clusters):
        return [
            IntegerVar(lb=2, ub=max_clusters, name="n_clusters"),
            StringVar(valid_sets=("ward", "complete", "average", "single"), name="linkage"),
        ]


class MhaSpectralClusteringTuner(MhaClusteringTuner):
    """Tune K, RBF kernel width and the spectral embedding assignment rule."""

    estimator_class = SpectralClustering

    def _default_bounds(self, X, max_clusters):
        return [
            IntegerVar(lb=2, ub=max_clusters, name="n_clusters"),
            FloatVar(lb=0.1, ub=2.0, name="gamma"),
            StringVar(valid_sets=("kmeans", "cluster_qr"), name="assign_labels"),
        ]
