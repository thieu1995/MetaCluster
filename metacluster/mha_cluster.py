"""Single-optimizer clustering models."""

import numpy as np
from mealpy import CategoricalVar, IntegerVar, StringVar

from metacluster.utils import cluster, mealpy_util as mu


class _Support:
    @classmethod
    def get_support(cls, name="all", verbose=True):
        """Show supported objectives, reporting metrics and optimizer names."""
        if name != "all" and name not in cls.SUPPORT:
            raise ValueError(f"{cls.__name__} does not support {name}.")
        result = cls.SUPPORT if name == "all" else cls.SUPPORT[name]
        if verbose:
            print(result)
        return result


class _BaseSearch(_Support):
    SUPPORT = {"obj": cluster.INTERNAL, "metrics": cluster.METRICS, "optimizer": list(mu.OPTIMIZERS)}

    def __init__(self, optimizer="OriginalGWO", optimizer_paras=None, seed=20):
        self.optimizer = optimizer
        self.optimizer_paras = optimizer_paras
        self.seed = seed
        self.best_agent = None
        self.convergence = None
        self.best_parameters = {}
        self.best_estimator = None

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def set_optimizer_paras(self, optimizer_paras):
        self.optimizer_paras = optimizer_paras

    def set_seed(self, seed):
        self.seed = mu.check_seed(seed)

    def set_optimizer_object(self, optimizer=None, optimizer_paras=None):
        self.optimizer = mu.make_optimizer(optimizer, optimizer_paras)

    def _solve(self, problem, mode, n_workers, termination):
        optimizer = mu.make_optimizer(self.optimizer, self.optimizer_paras)
        best = mu.solve(optimizer, problem, self.seed, mode, n_workers, termination)
        self.optimizer = optimizer
        self.obj = problem.obj_name
        self.best_agent = best
        self.best_score_ = float(best.target.fitness)
        self.convergence = list(optimizer.history.list_global_best_fit)
        return best.solution


class MhaKMeansTuner(_BaseSearch):
    """Tune scikit-learn KMeans using an internal PerMetrics objective."""

    def fit(
        self,
        X,
        mealpy_bound=None,
        max_clusters=10,
        obj="SSEI",
        verbose=True,
        mode="single",
        n_workers=None,
        termination=None,
    ):
        X = mu.features(X, min_samples=3)
        direction = cluster.check_metric(obj)
        if mealpy_bound is None:
            mealpy_bound = [
                IntegerVar(lb=2, ub=min(max_clusters, len(X) - 1), name="n_clusters"),
                StringVar(valid_sets=("k-means++", "random"), name="init"),
                CategoricalVar(valid_sets=(200, 250, 300, 350, 400, 450, 500), name="max_iter"),
                StringVar(valid_sets=("lloyd", "elkan"), name="algorithm"),
            ]
        problem = mu.KMeansParametersProblem(
            mealpy_bound,
            direction,
            X,
            obj,
            seed=mu.check_seed(self.seed),
            log_to="console" if verbose else None,
        )
        solution = self._solve(problem, mode, n_workers, termination)
        self.best_parameters = problem.decode_solution(solution)
        self.best_estimator = problem.get_model(solution)
        self.labels_ = self.best_estimator.labels_
        return self

    def predict(self, X):
        if self.best_estimator is None:
            raise ValueError("Call fit before predict.")
        return self.best_estimator.predict(X)


class MhaKCentersClustering(_BaseSearch):
    """Optimize center coordinates directly using training rows from a Data object."""

    SUPPORT = {**_BaseSearch.SUPPORT, "cluster_finder": cluster.FINDERS}

    def fit(
        self,
        data,
        cluster_finder="elbow",
        obj="SSEI",
        verbose=True,
        mode="single",
        n_workers=None,
        termination=None,
        n_clusters=None,
    ):
        """Use explicit K, otherwise count training labels or apply the seeded finder."""
        cluster.check_metric(obj)
        train = mu.training_data(data)
        k = mu.cluster_count(train, cluster_finder, self.seed, n_clusters)
        problem = mu.KCentersClusteringProblem.create(train, k, obj, verbose)
        solution = self._solve(problem, mode, n_workers, termination)
        self.cluster_finder = cluster_finder
        self.cluster_centers_ = np.reshape(solution, (k, train.X.shape[1]))
        self.labels_ = self.predict(train.X)
        return self

    def predict(self, X):
        """Assign new samples to the closest learned coordinates."""
        if self.best_agent is None:
            raise ValueError("Call fit before predict.")
        X = mu.features(X, self.cluster_centers_.shape[1])
        return mu.KCentersClusteringProblem.get_y_pred(X, self.cluster_centers_)
