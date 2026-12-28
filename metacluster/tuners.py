"""Preset scikit-learn clustering search spaces."""

import numpy as np
from mealpy import FloatVar, IntegerVar, StringVar
from sklearn.cluster import DBSCAN, AgglomerativeClustering, MiniBatchKMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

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


class MhaDBSCANTuner(MhaClusteringTuner):
    """Tune DBSCAN density thresholds using training neighbor distances and DBCVI."""

    estimator_class = DBSCAN
    default_objective = "DBCVI"

    def _default_bounds(self, X, max_clusters):
        neighbors = min(5, len(X))
        distances = NearestNeighbors(n_neighbors=neighbors).fit(X).kneighbors(X)[0][:, -1]
        positive = distances[distances > 0]
        if not positive.size:
            # Duplicated groups may have zero within-group distances.
            unique = np.unique(X, axis=0)
            if len(unique) < 2:
                raise ValueError("DBSCAN requires at least two distinct points.")
            positive = NearestNeighbors(n_neighbors=2).fit(unique).kneighbors(unique)[0][:, -1]
        low, high = np.quantile(positive, [0.1, 0.95])
        return [
            FloatVar(lb=low * 0.5, ub=high * 1.5, name="eps"),
            IntegerVar(lb=2, ub=min(len(X), 10), name="min_samples"),
        ]
