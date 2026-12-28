"""Common validation and picklable MEALPY problems."""

from copy import deepcopy
from numbers import Integral

import numpy as np
from mealpy import FloatVar, Optimizer, Problem, get_all_optimizers
from permetrics import ClusteringMetric
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_array

from metacluster.utils import cluster
from metacluster.utils.data_loader import Data


OPTIMIZERS = get_all_optimizers(verbose=False)


def check_seed(seed):
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be None or an integer between 0 and 2**32 - 1.")
    return int(seed)


def make_optimizer(optimizer, params=None):
    """Make an independent optimizer without modifying the input instance or parameters."""
    if params is not None and not isinstance(params, dict):
        raise TypeError("optimizer_paras must be a dictionary or None.")
    if isinstance(optimizer, str):
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"Unknown MEALPY optimizer {optimizer!r}.")
        return OPTIMIZERS[optimizer](**({"epoch": 250, "pop_size": 20} if params is None else params))
    if not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer must be a MEALPY optimizer name or instance.")
    model = deepcopy(optimizer)
    settings = dict(params or {})
    name = settings.pop("name", model.name)
    model.set_parameters(settings)
    model.name = name
    return model


def solve(optimizer, problem, seed, mode, n_workers, termination):
    if mode not in Optimizer.SUPPORTED_MODES:
        raise ValueError(f"mode must be one of {Optimizer.SUPPORTED_MODES}.")
    if mode in Optimizer.PARALLEL_MODES:
        if not optimizer.is_parallelizable:
            raise ValueError(f"{optimizer.get_name()} does not support parallel execution.")
        if n_workers is not None and (not isinstance(n_workers, Integral) or n_workers < 2):
            raise ValueError("Parallel modes require n_workers >= 2 or None.")
    elif n_workers is not None:
        raise ValueError("n_workers only applies to thread and process modes.")
    best = optimizer.solve(
        problem, mode=mode, n_workers=n_workers, termination=deepcopy(termination), seed=check_seed(seed)
    )
    if not np.isfinite(best.target.fitness) or best.target.fitness == problem.penalty:
        raise ValueError("No valid clustering found. Check the data, objective and search bounds.")
    return best


def features(X, n_features=None, min_samples=1):
    X = check_array(X, dtype=float, ensure_min_samples=min_samples)
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features, got {X.shape[1]}.")
    return X


def training_data(data):
    train = data.training_data()
    return Data(features(train.X, min_samples=3), train.y, train.name)


def cluster_count(data, finder, seed, n_clusters):
    if n_clusters is None:
        if data.y is not None:
            n_clusters = len(np.unique(data.y))
        elif finder in cluster.FINDERS:
            n_clusters = getattr(cluster, cluster.FINDERS[finder])(data.X, seed=check_seed(seed))
        else:
            raise ValueError(f"Unknown cluster_finder {finder!r}.")
    if not isinstance(n_clusters, Integral) or not 2 <= n_clusters < len(data.X):
        raise ValueError("n_clusters must be between 2 and n_samples - 1.")
    return int(n_clusters)


class ClusteringProblem(Problem):
    """Score only nondegenerate partitions. Keep invalid candidates out of the optimum."""

    @property
    def penalty(self):
        return 1e100 if self.minmax == "min" else -1e100

    def score_partition(self, X, labels, y=None):
        labels = np.asarray(labels)
        groups = np.unique(labels[labels != -1])
        if len(groups) < 2 or len(groups) >= np.count_nonzero(labels != -1):
            return self.penalty
        if self.obj_name != "DBCVI" and np.any(labels == -1):
            inliers = labels != -1
            X, labels = X[inliers], labels[inliers]
            if y is not None:
                y = y[inliers]
        evaluator = ClusteringMetric(y_true=y, y_pred=labels, X=X)
        try:
            value = getattr(evaluator, self.obj_name)(force_finite=False)
        except (ValueError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError):
            return self.penalty
        return float(value) if np.isfinite(value) else self.penalty


class EstimatorProblem(ClusteringProblem):
    """Fit a fresh clone per candidate. Validation data never enters fit_predict."""

    def __init__(self, bounds, minmax, X, obj_name, estimator, X_val=None, **kwargs):
        super().__init__(bounds, minmax, **kwargs)
        self.X, self.X_val = X, X_val
        self.estimator, self.obj_name = estimator, obj_name

    def fit_candidate(self, solution):
        model = clone(self.estimator).set_params(**self.decode_solution(solution))
        labels = model.fit_predict(self.X)
        return model, np.asarray(labels)

    def get_model(self, solution):
        return self.fit_candidate(solution)[0]

    def obj_func(self, solution):
        model, labels = self.fit_candidate(solution)
        if self.X_val is None:
            return self.score_partition(self.X, labels)
        return self.score_partition(self.X_val, model.predict(self.X_val))


class KMeansParametersProblem(EstimatorProblem):
    """Compatibility wrapper for callers constructing a KMeans problem directly."""

    def __init__(self, bounds=None, minmax="min", X=None, obj_name=None, seed=None, **kwargs):
        super().__init__(
            bounds, minmax, X, obj_name, KMeans(n_init="auto", random_state=seed), seed=seed, **kwargs
        )


class KCentersClusteringProblem(ClusteringProblem):
    """Optimize continuous coordinates, assigning each sample to its nearest center."""

    def __init__(self, bounds=None, minmax="min", data=None, obj_name=None, **kwargs):
        super().__init__(bounds, minmax, **kwargs)
        self.data = data
        self.obj_name = obj_name

    @classmethod
    def create(cls, data, k, obj, verbose):
        bounds = FloatVar(
            lb=np.tile(data.X.min(axis=0), k), ub=np.tile(data.X.max(axis=0), k), name="center_weights"
        )
        return cls(
            bounds,
            cluster.check_metric(obj, data.y is not None),
            data,
            obj,
            log_to="console" if verbose else None,
        )

    @staticmethod
    def get_y_pred(X, solution):
        centers = np.reshape(solution, (-1, X.shape[1]))
        return cdist(X, centers, metric="sqeuclidean").argmin(axis=1)

    def get_metrics(self, solution=None, list_metric=None, list_paras=None):
        labels = self.get_y_pred(self.data.X, solution)
        evaluator = ClusteringMetric(y_true=self.data.y, y_pred=labels, X=self.data.X)
        return evaluator.get_metrics_by_list_names(list_metric, list_paras)

    def obj_func(self, solution):
        labels = self.get_y_pred(self.data.X, solution)
        return self.score_partition(self.data.X, labels, self.data.y)
