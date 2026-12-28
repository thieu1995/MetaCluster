"""Cluster-count selection and PerMetrics score discovery."""

from inspect import signature
from numbers import Integral

import numpy as np
from permetrics import ClusteringMetric
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

DEFAULT_LIST_CLUSTERS = list(range(2, 11))


def get_all_clustering_metrics(internal_only=False):
    """Return metric names and optimization directions, optionally excluding reference labels."""
    return {
        name: info["type"]
        for name, info in ClusteringMetric.SUPPORT.items()
        if info["type"] in ("min", "max")
        and (not internal_only or "y_true" not in signature(getattr(ClusteringMetric, name)).parameters)
    }


METRICS = get_all_clustering_metrics()
INTERNAL = get_all_clustering_metrics(internal_only=True)
FINDERS = {
    "elbow": "get_clusters_by_elbow",
    "gap": "get_clusters_by_gap_statistic",
    "silhouette": "get_clusters_by_silhouette_score",
    "davies_bouldin": "get_clusters_by_davies_bouldin",
    "calinski_harabasz": "get_clusters_by_calinski_harabasz",
    "bayesian_information": "get_clusters_by_bic",
    "bayesian_ìnormation": "get_clusters_by_bic",  # Legacy spelling
    "bic": "get_clusters_by_bic",
    "all_min": "get_clusters_all_min",
    "all_max": "get_clusters_all_max",
    "all_mean": "get_clusters_all_mean",
    "all_majority": "get_clusters_all_majority",
}


def check_metric(name, labelled=False):
    if name not in METRICS:
        raise ValueError(f"Unknown clustering metric {name!r}. Choose from {list(METRICS)}.")
    if not labelled and name not in INTERNAL:
        raise ValueError(f"{name} requires reference labels. Choose an internal metric.")
    return METRICS[name]


def _counts(X, values):
    limit = min(len(X) - 1, len(np.unique(X, axis=0)))
    if values is None:
        values = [k for k in DEFAULT_LIST_CLUSTERS if k <= limit]
    counts = list(values)
    if not counts or any(not isinstance(k, Integral) or not 2 <= k <= limit for k in counts):
        raise ValueError(f"Need at least one valid cluster count between 2 and {limit}.")
    return sorted(set(counts))


def get_clusters_by_elbow(X, list_clusters=None, seed=20, **kwargs):
    """Find the candidate farthest from the line joining the two endpoint inertias."""
    counts = _counts(X, list_clusters)
    if len(counts) < 3:
        return counts[0]
    inertia = [KMeans(k, n_init=10, random_state=seed).fit(X).inertia_ for k in counts]
    distances = np.abs(
        (inertia[-1] - inertia[0]) * (np.asarray(counts) - counts[0])
        - (counts[-1] - counts[0]) * (np.asarray(inertia) - inertia[0])
    )
    return counts[np.argmax(distances)]


def compute_Wk(data, classification_result):
    """Return within-cluster sum of squares."""
    groups = (data[classification_result == label] for label in np.unique(classification_result))
    return sum(np.square(group - group.mean(axis=0)).sum() for group in groups)


def compute_gap_statistic(X, refs=None, B=10, list_K=None, N_init=10, seed=20):
    """Compare log inertia to B uniform reference datasets, shaped (samples, features, B)."""
    X = np.asarray(X)
    counts = _counts(X, list_K)
    if refs is None:
        if not isinstance(B, Integral) or B < 1:
            raise ValueError("B must be a positive integer.")
        rng = np.random.default_rng(seed)
        refs = rng.uniform(X.min(axis=0)[:, None], X.max(axis=0)[:, None], (*X.shape, B))
    else:
        refs = np.asarray(refs)
        if refs.ndim != 3 or refs.shape[:2] != X.shape or not refs.shape[2]:
            raise ValueError("refs must have shape (n_samples, n_features, B).")
        B = refs.shape[2]

    def log_inertia(matrix, k):
        model = KMeans(k, n_init=N_init, random_state=seed).fit(matrix)
        return np.log(max(model.inertia_, np.finfo(float).tiny))

    observed = [log_inertia(X, k) for k in counts]
    reference = np.array([[log_inertia(sample, k) for sample in np.moveaxis(refs, 2, 0)] for k in counts])
    return reference.mean(axis=1) - observed, reference.std(axis=1) * np.sqrt(1 + 1 / B), counts


def get_clusters_by_gap_statistic(X, list_clusters=None, B=10, N_init=10, seed=20, **kwargs):
    gaps, errors, counts = compute_gap_statistic(X, list_K=list_clusters, B=B, N_init=N_init, seed=seed)
    matches = np.flatnonzero(gaps[:-1] >= gaps[1:] - errors[1:])
    return counts[matches[0]] if len(matches) else counts[-1]


def _choose(X, counts, score, seed, select=max):
    def measure(k):
        labels = KMeans(k, n_init=10, random_state=seed).fit_predict(X)
        return score(X, labels)

    return select(_counts(X, counts), key=measure)


def get_clusters_by_silhouette_score(X, list_clusters=None, seed=20, **kwargs):
    def silhouette(matrix, labels):
        return ClusteringMetric(X=matrix, y_pred=labels).SI()

    return _choose(X, list_clusters, silhouette, seed)


def get_clusters_by_davies_bouldin(X, list_clusters=None, seed=20, **kwargs):
    return _choose(X, list_clusters, metrics.davies_bouldin_score, seed, min)


def get_clusters_by_calinski_harabasz(X, list_clusters=None, seed=20, **kwargs):
    return _choose(X, list_clusters, metrics.calinski_harabasz_score, seed)


def get_clusters_by_bic(X, list_clusters=None, seed=20, **kwargs):
    """Minimize BIC, including when every candidate has positive BIC."""

    def bic(k):
        return GaussianMixture(k, n_init=10, max_iter=1000, random_state=seed).fit(X).bic(X)

    return min(_counts(X, list_clusters), key=bic)


def compute_all_methods(X, list_clusters=None, **kwargs):
    return [
        method(X, list_clusters, **kwargs)
        for method in (
            get_clusters_by_elbow,
            get_clusters_by_gap_statistic,
            get_clusters_by_silhouette_score,
            get_clusters_by_davies_bouldin,
            get_clusters_by_calinski_harabasz,
            get_clusters_by_bic,
        )
    ]


def get_clusters_all_min(X, list_clusters=None, **kwargs):
    return min(compute_all_methods(X, list_clusters, **kwargs))


def get_clusters_all_max(X, list_clusters=None, **kwargs):
    return max(compute_all_methods(X, list_clusters, **kwargs))


def get_clusters_all_mean(X, list_clusters=None, **kwargs):
    return int(np.mean(compute_all_methods(X, list_clusters, **kwargs)))


def get_clusters_all_majority(X, list_clusters=None, **kwargs):
    counts = compute_all_methods(X, list_clusters, **kwargs)
    return max(sorted(set(counts)), key=counts.count)
