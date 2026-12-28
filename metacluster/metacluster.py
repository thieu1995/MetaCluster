"""Repeatable comparisons of metaheuristic clustering models."""

import time
from itertools import product
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from metacluster._comparison import CLUSTERERS, parameters, prepare_searches, report_scores
from metacluster.mha_cluster import MhaKCentersClustering, _Support
from metacluster.utils import cluster
from metacluster.utils import mealpy_util as mu
from metacluster.utils.data_loader import Data
from metacluster.utils.io_util import write_dict_to_csv
from metacluster.utils.visualize_util import export_boxplot_figures, export_convergence_figures


class MetaCluster(_Support):
    """Compare optimizers on the same sequence of trials for each objective.

    Pass optimizer names or instances in list_optimizer and matching dictionaries in
    list_paras. External objectives require labels and perform supervised selection.
    A Data split reserves test rows. A predictive tuner can select on validation
    rows, while a CV tuner builds folds inside the training split.
    """

    SUPPORT = {
        **MhaKCentersClustering.SUPPORT,
        "obj": {**cluster.METRICS, "inertia": "min"},
        "clusterer": list(CLUSTERERS),
    }
    FILENAME_LABELS = "result_labels"
    FILENAME_METRICS = "result_metrics"
    FILENAME_METRICS_MEAN = "result_metrics_mean"
    FILENAME_METRICS_STD = "result_metrics_std"
    FILENAME_CONVERGENCES = "result_convergences"
    HYPHEN_SYMBOL = "="

    def __init__(self, list_optimizer=None, list_paras=None, list_obj=None, n_trials=5, seed=20):
        self.list_optimizer = list_optimizer
        self.list_paras = list_paras
        self.list_obj = list_obj
        self.n_trials = n_trials
        self.seed = seed

    def _optimizers(self):
        if not isinstance(self.list_optimizer, (list, tuple)) or not self.list_optimizer:
            raise ValueError("list_optimizer must be a non-empty list or tuple.")
        params = self.list_paras
        if params is None:
            params = [None] * len(self.list_optimizer)
        if not isinstance(params, (list, tuple)) or len(params) != len(self.list_optimizer):
            raise ValueError("list_paras must match list_optimizer.")
        models = [mu.make_optimizer(opt, settings) for opt, settings in zip(self.list_optimizer, params)]
        if len({model.get_name() for model in models}) != len(models):
            raise ValueError("Give each optimizer a unique name in list_paras.")
        return models

    @staticmethod
    def _metrics(names, labelled):
        if not isinstance(names, (list, tuple, np.ndarray)) or len(names) == 0:
            raise ValueError("Provide a non-empty sequence of clustering metrics.")
        for name in names:
            cluster.check_metric(name, labelled)
        return list(dict.fromkeys(names))

    def execute(
        self,
        data=None,
        cluster_finder="elbow",
        list_metric=None,
        save_path="history",
        verbose=True,
        mode="single",
        n_workers=None,
        termination=None,
        n_clusters=None,
        *,
        clusterers=None,
        evaluation="train",
    ):
        """Compare every optimizer with each clusterer, objective and trial.

        Parameters
        ----------
        data : Data
            Features, optional labels and optional splits. Test rows remain untouched.
        clusterers : class, instance, str, sequence or dict, optional
            Defaults to MhaKCentersClustering. Pass a mapping from a class or
            configured instance to its fit options for different search spaces.
            The experiment controls the optimizer, seed, objective and execution mode.
        evaluation : {"train", "validation"}
            Which rows to report in result_metrics and result_labels. Selection
            follows the individual model's fit rules regardless of this setting.
        list_metric : sequence, optional
            PerMetrics scores to report. Defaults to the requested objectives,
            or SI when using model defaults or the medoid inertia objective.
        save_path : str or Path
            Parent directory for dataset-specific results. Existing runs are preserved.
        cluster_finder, n_clusters : optional
            K selection for center searches. Explicit K also applies to medoids.
        verbose, mode, n_workers, termination : optional
            Shared MEALPY settings. Trials and clusterers run sequentially.

        Returns
        -------
        MetaCluster
            The completed experiment. Access per-trial metrics through ``results_``.
        """
        if isinstance(self.n_trials, bool) or not isinstance(self.n_trials, Integral) or self.n_trials < 1:
            raise ValueError("n_trials must be a positive integer.")
        if not isinstance(data, Data):
            raise TypeError("Pass a Data object to execute.")
        train = mu.training_data(data)
        if evaluation == "train":
            X, y = train.X, train.y
        elif evaluation == "validation" and data.X_val is not None:
            X, y = mu.features(data.X_val, train.X.shape[1], min_samples=3), data.y_val
        else:
            raise ValueError("Use evaluation='train' or provide a validation split for 'validation'.")
        seed = mu.check_seed(self.seed)
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        self.trial_seeds_ = [(seed + i) % 2**32 for i in range(self.n_trials)]
        optimizers = self._optimizers()
        objectives = self.list_obj
        if objectives is not None:
            if not isinstance(objectives, (list, tuple, np.ndarray)) or len(objectives) == 0:
                raise ValueError("list_obj must be a non-empty sequence or None.")
            objectives = list(dict.fromkeys(objectives))
        plans = prepare_searches(
            clusterers, objectives, data, train, seed, cluster_finder, n_clusters, evaluation
        )
        if list_metric is None:
            list_metric = objectives if objectives and "inertia" not in objectives else ["SI"]
        self.list_metric = self._metrics(list_metric, y is not None)
        self.objectives_ = list(dict.fromkeys(obj for plan in plans for obj in plan.objectives))
        self.clusterers_ = [plan.name for plan in plans]
        self.save_path = self._run_folder(Path(save_path) / train.get_name())
        execution = dict(verbose=verbose, mode=mode, n_workers=n_workers, termination=termination)
        records = []
        summary_fields = ["n_clusters", "time_run", "best_score", "n_noise", *self.list_metric]
        for plan in plans:
            for optimizer, obj in product(optimizers, plan.objectives):
                group = dict(
                    clusterer=plan.name, optimizer=optimizer.get_name(), obj=obj, evaluation=evaluation
                )
                rows = []
                for trial, trial_seed in enumerate(self.trial_seeds_, 1):
                    info = {**group, "trial": trial, "seed": trial_seed}
                    if verbose:
                        print(f"Running {info}")
                    start = time.perf_counter()
                    model = plan.run(data, train, optimizer, trial_seed, obj, execution)
                    elapsed = time.perf_counter() - start
                    record = self._report_trial(model, info, X, y, elapsed)
                    records.append(record)
                    rows.append({key: record[key] for key in summary_fields})
                frame = pd.DataFrame(rows)
                self._write(self.FILENAME_METRICS_MEAN, {**group, **frame.mean().to_dict()})
                self._write(
                    self.FILENAME_METRICS_STD, {**group, **frame.std(ddof=int(len(rows) > 1)).to_dict()}
                )
        self.results_ = pd.DataFrame(records)
        return self

    def _report_trial(self, model, info, X, y, elapsed):
        labels = model.labels_ if info["evaluation"] == "train" else model.predict(X)
        info["selection"] = getattr(model, "selection_", "train")
        info["n_clusters"] = len(np.unique(model.labels_[model.labels_ != -1]))
        record = {
            **info,
            "time_run": elapsed,
            "best_score": model.best_score_,
            "n_noise": int(np.count_nonzero(labels == -1)),
            **report_scores(X, y, labels, self.list_metric),
            "best_parameters": parameters(model),
        }
        self._write(self.FILENAME_METRICS, record)
        self._write(self.FILENAME_LABELS, {**info, "y_pred": self.HYPHEN_SYMBOL.join(map(str, labels))})
        curve = self.HYPHEN_SYMBOL.join(map(str, model.convergence))
        self._write(self.FILENAME_CONVERGENCES, {**info, "fitness": curve})
        return record

    @staticmethod
    def _run_folder(folder):
        run = folder
        index = 1
        while any(run.glob("result_*.csv")):
            index += 1
            run = folder / f"run-{index}"
        return str(run)

    def _write(self, filename, values):
        write_dict_to_csv(values, save_path=self.save_path, file_name=filename)

    @staticmethod
    def _get_figure_size(n_models):
        if n_models <= 3:
            figure_size = (450, 550)
        elif n_models <= 5:
            figure_size = (600, 550)
        elif n_models <= 7:
            figure_size = (750, 550)
        elif n_models <= 9:
            figure_size = (900, 550)
        else:
            figure_size = (1050, 550)
        return figure_size

    def _plot_groups(self, filename, file_name):
        frame = pd.read_csv(
            Path(self.save_path) / f"{filename}.csv",
            dtype={"fitness": str, "optimizer": str},
            keep_default_na=False,
        )
        for (clusterer, obj), group in frame.groupby(["clusterer", "obj"], sort=False):
            prefix = file_name if len(self.clusterers_) == 1 else f"{file_name}-{clusterer}"
            yield obj, group, f"{prefix}-{obj}"

    def save_boxplots(
        self,
        figure_size=None,
        xlabel="Optimizer",
        list_ylabel=None,
        title="Boxplot of comparison models",
        show_legend=True,
        show_mean_only=False,
        exts=(".png", ".pdf"),
        file_name="boxplot",
    ):
        """Save separate distributions for each clusterer, objective and reporting metric.

        Supply a (width, height) pair in pixels and one optional label per metric.
        Each multi-model filename includes the clusterer class to prevent collisions.
        """
        if figure_size is None:
            figure_size = self._get_figure_size(len(self.list_optimizer))
        if len(figure_size) != 2:
            raise ValueError("figure_size must contain width and height.")
        labels = self.list_metric if list_ylabel is None else list_ylabel
        if len(labels) != len(self.list_metric):
            raise ValueError("list_ylabel should have the same length as list_metric.")
        for _, group, prefix in self._plot_groups(self.FILENAME_METRICS, file_name):
            for metric, label in zip(self.list_metric, labels):
                df = group[["optimizer", metric]].copy()
                df[metric] = pd.to_numeric(df[metric])
                export_boxplot_figures(
                    df,
                    figure_size=figure_size,
                    xlabel=xlabel,
                    ylabel=f"{label} value",
                    title=title,
                    show_legend=show_legend,
                    show_mean_only=show_mean_only,
                    exts=exts,
                    file_name=f"{prefix}-{metric}",
                    save_path=self.save_path,
                )

    def save_convergences(
        self,
        figure_size=None,
        xlabel="Epoch",
        list_ylabel=None,
        title="Convergence chart of comparison models",
        exts=(".png", ".pdf"),
        file_name="convergence",
    ):
        """Plot each trial and the mean of available curves per clusterer and objective."""
        if figure_size is None:
            figure_size = (850 if len(self.list_optimizer) >= 7 else 700, 500)
        if len(figure_size) != 2:
            raise ValueError("figure_size must contain width and height.")
        labels = self.objectives_ if list_ylabel is None else list_ylabel
        if len(labels) != len(self.objectives_):
            raise ValueError("list_ylabel should have the same length as the objectives.")
        names = dict(zip(self.objectives_, labels))
        for obj, group, prefix in self._plot_groups(self.FILENAME_CONVERGENCES, file_name):
            curves = []
            for trial, rows in group.groupby("trial", sort=False):
                frame = pd.DataFrame(
                    {
                        row.optimizer: pd.Series(row.fitness.split(self.HYPHEN_SYMBOL), dtype=float)
                        for row in rows.itertuples()
                    }
                )
                curves.append(frame)
                export_convergence_figures(
                    frame,
                    figure_size=figure_size,
                    xlabel=xlabel,
                    ylabel=f"{names[obj]} fitness value",
                    title=title,
                    exts=exts,
                    file_name=f"{prefix}-{trial}",
                    save_path=self.save_path,
                )
            mean = pd.concat(curves).groupby(level=0).mean()
            export_convergence_figures(
                mean,
                figure_size=figure_size,
                xlabel=xlabel,
                ylabel=f"Average {names[obj]} value",
                title=title,
                exts=exts,
                file_name=f"{prefix}-mean",
                save_path=self.save_path,
            )
