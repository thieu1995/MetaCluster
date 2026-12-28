"""Prepare and run independent searches for a MetaCluster comparison."""

import json
from copy import copy
from dataclasses import dataclass

import numpy as np
from permetrics import ClusteringMetric

from metacluster.mha_cluster import MhaClusteringTuner, MhaKCentersClustering, MhaKMeansTuner
from metacluster.structure import MhaFeatureSelectionTuner, MhaKMedoidsClustering
from metacluster.tuners import (
    MhaAgglomerativeClusteringTuner,
    MhaDBSCANTuner,
    MhaGaussianMixtureTuner,
    MhaMiniBatchKMeansTuner,
    MhaSpectralClusteringTuner,
)
from metacluster.utils import cluster
from metacluster.utils import mealpy_util as mu
from metacluster.validation import MhaCVClusteringTuner

CLUSTERERS = {
    cls.__name__: cls
    for cls in (
        MhaKCentersClustering,
        MhaKMedoidsClustering,
        MhaClusteringTuner,
        MhaKMeansTuner,
        MhaMiniBatchKMeansTuner,
        MhaGaussianMixtureTuner,
        MhaAgglomerativeClusteringTuner,
        MhaSpectralClusteringTuner,
        MhaDBSCANTuner,
        MhaFeatureSelectionTuner,
        MhaCVClusteringTuner,
    )
}


@dataclass
class SearchPlan:
    template: object
    options: dict
    objectives: list

    @property
    def name(self):
        return type(self.template).__name__

    def run(self, data, train, optimizer, seed, obj, execution):
        # fit replaces learned state. MEALPY copies the optimizer and sklearn clones the estimator.
        model = copy(self.template)
        model.set_optimizer(optimizer)
        model.set_optimizer_paras(None)
        model.set_seed(seed)
        if isinstance(model, MhaKCentersClustering):
            # Preserve the runner's labeled objectives and use one K across all trials.
            return model._fit_centers(train, self.options["n_clusters"], obj, **execution)
        return model.fit(data, obj=obj, **self.options, **execution)


def _template(value):
    if isinstance(value, str):
        if value not in CLUSTERERS:
            raise ValueError(f"Unknown clusterer {value!r}.")
        value = CLUSTERERS[value]
    if isinstance(value, type) and value in CLUSTERERS.values():
        value = value()
    if type(value) not in CLUSTERERS.values():
        raise TypeError("Use a supported MetaCluster class, class name or configured instance.")
    return value


def prepare_searches(clusterers, objectives, data, train, seed, finder, n_clusters, evaluation):
    """Validate all model/metric combinations before writing trial results."""
    if clusterers is None:
        clusterers = [MhaKCentersClustering]
    if isinstance(clusterers, dict):
        items = clusterers.items()
    else:
        if not isinstance(clusterers, (list, tuple)):
            clusterers = [clusterers]
        items = [(value, {}) for value in clusterers]
    if not items:
        raise ValueError("Provide at least one clusterer.")
    plans = []
    for value, options in items:
        model = _template(value)
        if not isinstance(options, dict):
            raise TypeError("Each clusterer must map to a dictionary of fit options.")
        options = options.copy()
        plan = SearchPlan(model, options, objectives or [model.default_objective])
        if any(other.name == plan.name for other in plans):
            raise ValueError(f"Duplicate clusterer {plan.name}.")
        if isinstance(model, MhaKCentersClustering):
            allowed = {"n_clusters", "cluster_finder"}
            options["n_clusters"] = mu.cluster_count(
                train, options.pop("cluster_finder", finder), seed, options.get("n_clusters", n_clusters)
            )
        elif isinstance(model, MhaKMedoidsClustering):
            allowed = {"n_clusters", "metric"}
            if n_clusters is not None:
                options.setdefault("n_clusters", n_clusters)
        else:
            allowed = {"max_clusters", "mealpy_bound"}
            if type(model) is MhaClusteringTuner and options.get("mealpy_bound") is None:
                raise ValueError("Provide mealpy_bound for MhaClusteringTuner.")
            if evaluation == "validation" and model.selection == "train":
                raise ValueError(f"{plan.name} cannot predict validation rows.")
            if model.selection == "cv" and data.scaler_ is not None:
                raise ValueError("Pass unscaled training rows for cross-validation.")
        if set(options) - allowed:
            raise ValueError(f"Unsupported fit options for {plan.name}: {sorted(set(options) - allowed)}.")
        for obj in plan.objectives:
            if obj == "inertia" and isinstance(model, MhaKMedoidsClustering):
                continue
            cluster.check_metric(obj, isinstance(model, MhaKCentersClustering) and train.y is not None)
        plans.append(plan)
    return plans


def parameters(model):
    """Serialize fitted estimator parameters, including NumPy values, as a CSV field."""
    params = model.best_parameters
    if isinstance(model, MhaKMedoidsClustering):
        params = {"medoid_indices": model.medoid_indices_, "metric": model.metric_}
    elif isinstance(model, MhaKCentersClustering):
        params = {"n_clusters": len(model.cluster_centers_)}

    def encode(value):
        return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else str(value)

    return json.dumps(params, default=encode, sort_keys=True)


def report_scores(X, y, labels, names):
    """Keep noise for external metrics and DBCVI, exclude it from other internal scores."""
    full = ClusteringMetric(X=X, y_true=y, y_pred=labels)
    mask = labels != -1
    clean = full if mask.all() else ClusteringMetric(X=X[mask], y_pred=labels[mask])
    count = len(np.unique(labels[mask]))
    scores = {}
    for name in names:
        internal = name in cluster.INTERNAL
        if internal and not 2 <= count < mask.sum():
            scores[name] = np.nan
        else:
            evaluator = clean if internal and name != "DBCVI" else full
            scores[name] = getattr(evaluator, name)()
    return scores
