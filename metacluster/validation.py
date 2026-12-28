"""Cross-validated search for predictive clustering estimators."""

from numbers import Integral

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metacluster.mha_cluster import MhaKMeansTuner
from metacluster.utils.mealpy_util import EstimatorProblem


class _CVProblem(EstimatorProblem):
    def obj_func(self, solution):
        params = self.decode_solution(solution)
        scores = []
        for train, validation in self.folds:
            model = clone(self.estimator).set_params(**params)
            model.fit(train)
            score = self.score_partition(validation, model.predict(validation))
            if score == self.penalty:
                return self.penalty
            scores.append(score)
        return float(np.mean(scores))

    def fit_candidate(self, solution):
        model = clone(self.estimator).set_params(**self.decode_solution(solution))
        if self.standardize:
            model = make_pipeline(StandardScaler(), model)
        return model, model.fit_predict(self.X)


class MhaCVClusteringTuner(MhaKMeansTuner):
    """Select parameters by mean validation score on fixed shuffled K-fold splits.

    The default clusterer is KMeans. For another predictive estimator, supply
    estimator and matching mealpy_bound. Each fold fits its own StandardScaler
    unless standardize=False. The final model refits on all provided rows.
    """

    selection = "cv"
    problem_class = _CVProblem
    default_objective = "SI"

    def __init__(
        self,
        optimizer="OriginalGWO",
        optimizer_paras=None,
        seed=20,
        *,
        estimator=None,
        cv=3,
        standardize=True,
    ):
        super().__init__(optimizer, optimizer_paras, seed, estimator=estimator)
        if not hasattr(self.estimator, "predict"):
            raise ValueError("Cross-validation requires an estimator with predict.")
        if not isinstance(cv, Integral) or cv < 2:
            raise ValueError("cv must be an integer >= 2.")
        self.cv = int(cv)
        self.standardize = standardize

    def _default_bounds(self, X, max_clusters):
        smallest_train = len(X) - int(np.ceil(len(X) / self.cv))
        return super()._default_bounds(X, min(max_clusters, smallest_train - 1))

    def _make_problem(self, X, X_val, bounds, obj, verbose):
        if X_val is not None:
            raise ValueError("Do not supply X_val when using cross-validation.")
        if len(X) // self.cv < 3:
            raise ValueError("cv requires at least three validation rows per fold.")
        problem = super()._make_problem(X, None, bounds, obj, verbose)
        splitter = KFold(n_splits=self.cv, shuffle=True, random_state=problem.seed)
        problem.standardize = self.standardize
        problem.folds = []
        for train, val in splitter.split(X):
            a, b = X[train], X[val]
            if self.standardize:
                scaler = StandardScaler().fit(a)
                a, b = scaler.transform(a), scaler.transform(b)
            problem.folds.append((a, b))
        return problem
