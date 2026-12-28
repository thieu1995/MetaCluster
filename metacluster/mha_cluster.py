"""Single-optimizer clustering models."""

from numbers import Integral

import numpy as np
from mealpy import CategoricalVar, IntegerVar, StringVar
from mealpy.utils.space import BaseVar
from sklearn.base import clone
from sklearn.cluster import KMeans, MiniBatchKMeans

from metacluster.utils import cluster
from metacluster.utils import mealpy_util as mu
from metacluster.utils.data_loader import Data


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


class MhaClusteringTuner(_BaseSearch):
    """Tune a cloneable scikit-learn clusterer with MEALPY variables.

    Supply a clusterer via the estimator keyword and name every search variable
    after a parameter from its get_params(). Unset random states inherit seed.
    Models without predict support only in-sample objectives and fit_predict.
    """

    estimator_class = None
    default_objective = "SI"
    problem_class = mu.EstimatorProblem

    def __init__(self, optimizer="OriginalGWO", optimizer_paras=None, seed=20, *, estimator=None):
        super().__init__(optimizer, optimizer_paras, seed)
        if estimator is None and self.estimator_class is not None:
            kwargs = {"n_init": "auto"} if self.estimator_class in (KMeans, MiniBatchKMeans) else {}
            estimator = self.estimator_class(**kwargs)
        if not hasattr(estimator, "fit_predict") or not hasattr(estimator, "get_params"):
            raise TypeError("estimator must implement get_params and fit_predict.")
        self.estimator = estimator

    @property
    def selection(self):
        """How this estimator selects candidates when a validation split exists."""
        return "validation" if hasattr(self.estimator, "predict") else "train"

    def _default_bounds(self, X, max_clusters):
        raise ValueError("Provide mealpy_bound for a custom estimator.")

    def _bounds(self, X, mealpy_bound, max_clusters):
        if mealpy_bound is None:
            if isinstance(max_clusters, bool) or not isinstance(max_clusters, Integral) or max_clusters < 2:
                raise ValueError("max_clusters must be an integer >= 2.")
            mealpy_bound = self._default_bounds(X, min(max_clusters, len(X) - 1))
        bounds = [mealpy_bound] if isinstance(mealpy_bound, BaseVar) else list(mealpy_bound)
        if not bounds or not all(isinstance(var, BaseVar) for var in bounds):
            raise ValueError("mealpy_bound must contain MEALPY variables.")
        names = {var.name for var in bounds}
        if len(names) != len(bounds):
            raise ValueError("Each search variable needs a unique name.")
        unknown = names.difference(self.estimator.get_params())
        if unknown:
            raise ValueError(f"Unknown estimator parameters: {sorted(unknown)}.")
        return bounds

    def _make_problem(self, X, X_val, bounds, obj, verbose):
        estimator = clone(self.estimator)
        # Keep the estimator deterministic across candidates and the final refit.
        seed = mu.check_seed(self.seed)
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        estimator.set_params(
            **{
                key: seed
                for key, value in estimator.get_params().items()
                if key.split("__")[-1] == "random_state" and value is None
            }
        )
        return self.problem_class(
            bounds,
            cluster.check_metric(obj),
            X,
            obj,
            estimator,
            X_val=X_val,
            seed=seed,
            log_to="console" if verbose else None,
        )

    def fit(
        self,
        X,
        mealpy_bound=None,
        max_clusters=10,
        obj=None,
        verbose=True,
        mode="single",
        n_workers=None,
        termination=None,
        *,
        X_val=None,
    ):
        """Optimize on training labels or predictions on X_val, then refit only on X.

        Pass a feature matrix or a Data object. With Data, fit on training rows
        and use stored validation rows for predictive holdout tuning. Cross-validation
        and transductive models select on training rows only. Test rows stay unused.
        Supply MEALPY variables in mealpy_bound
        to replace a preset space. The optimizer minimizes or maximizes obj according
        to PerMetrics. mode, n_workers and termination are passed to MEALPY.
        """
        if isinstance(X, Data):
            if self.selection == "cv" and X.scaler_ is not None:
                raise ValueError(
                    "Pass unscaled training rows for cross-validation. Fit scalers inside folds."
                )
            if self.selection == "validation" and X.X_val is not None:
                if X_val is not None:
                    raise ValueError("Validation data supplied twice. Omit X_val when using a Data split.")
                X_val = X.X_val
            X = X.training_data().X
        X = mu.features(X, min_samples=3)
        if X_val is not None:
            if not hasattr(self.estimator, "predict"):
                raise ValueError("Validation requires an estimator with predict.")
            X_val = mu.features(X_val, X.shape[1], min_samples=3)
        bounds = self._bounds(X, mealpy_bound, max_clusters)
        problem = self._make_problem(
            X, X_val, bounds, self.default_objective if obj is None else obj, verbose
        )
        solution = self._solve(problem, mode, n_workers, termination)
        self.best_parameters = problem.decode_solution(solution)
        self.best_estimator, self.labels_ = problem.fit_candidate(solution)
        self.selection_ = "train" if self.selection == "validation" and X_val is None else self.selection
        self.n_features_in_ = X.shape[1]
        return self

    def fit_predict(self, X, **kwargs):
        """Fit and return the training labels, including noise labels."""
        return self.fit(X, **kwargs).labels_

    def predict(self, X):
        """Predict new rows only if the underlying estimator supports prediction."""
        if self.best_estimator is None:
            raise ValueError("Call fit before predict.")
        if not hasattr(self.best_estimator, "predict"):
            raise NotImplementedError(
                "This clusterer has no predict. Use labels_ or fit_predict on training data."
            )
        return self.best_estimator.predict(mu.features(X, self.n_features_in_))


class MhaKMeansTuner(MhaClusteringTuner):
    """Tune KMeans cluster count, initialization, iteration limit and algorithm (default SSEI)."""

    estimator_class = KMeans
    default_objective = "SSEI"

    def _default_bounds(self, X, max_clusters):
        return [
            IntegerVar(lb=2, ub=max_clusters, name="n_clusters"),
            StringVar(valid_sets=("k-means++", "random"), name="init"),
            CategoricalVar(valid_sets=(200, 250, 300, 350, 400, 450, 500), name="max_iter"),
            StringVar(valid_sets=("lloyd", "elkan"), name="algorithm"),
        ]


class MhaKCentersClustering(_BaseSearch):
    """Optimize center coordinates directly using training rows from a Data object."""

    SUPPORT = {**_BaseSearch.SUPPORT, "cluster_finder": cluster.FINDERS}
    default_objective = "SSEI"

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
        self.cluster_finder = cluster_finder
        return self._fit_centers(train, k, obj, verbose, mode, n_workers, termination)

    def _fit_centers(self, train, k, obj, verbose, mode, n_workers, termination):
        problem = mu.KCentersClusteringProblem.create(train, k, obj, verbose)
        solution = self._solve(problem, mode, n_workers, termination)
        self.cluster_centers_ = np.reshape(solution, (k, train.X.shape[1]))
        self.labels_ = self.predict(train.X)
        return self

    def predict(self, X):
        """Assign new samples to the closest learned coordinates."""
        if self.best_agent is None:
            raise ValueError("Call fit before predict.")
        X = mu.features(X, self.cluster_centers_.shape[1])
        return mu.KCentersClusteringProblem.get_y_pred(X, self.cluster_centers_)
