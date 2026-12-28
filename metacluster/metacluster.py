"""Repeatable comparisons of metaheuristic center optimizers."""

import time
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from metacluster.mha_cluster import MhaKCentersClustering, _Support
from metacluster.utils import cluster
from metacluster.utils import mealpy_util as mu
from metacluster.utils.io_util import write_dict_to_csv
from metacluster.utils.visualize_util import export_boxplot_figures, export_convergence_figures


class MetaCluster(_Support):
    """Compare optimizers on the same sequence of trials for each objective.

    Pass optimizer names or instances in list_optimizer and matching dictionaries in
    list_paras. External objectives require labels and perform supervised selection.
    Only training rows are used if the Data object has been split.
    """

    SUPPORT = {**MhaKCentersClustering.SUPPORT, "obj": cluster.METRICS}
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
    ):
        """Write trial labels, scores, elapsed seconds, convergence and summary CSV files.

        Trial one uses the root seed. Later trials use consecutive 32-bit seeds.
        Existing results are preserved in place and new runs get a separate folder.
        """
        if isinstance(self.n_trials, bool) or not isinstance(self.n_trials, Integral) or self.n_trials < 1:
            raise ValueError("n_trials must be a positive integer.")
        train = mu.training_data(data)
        models = self._optimizers()
        objectives = self._metrics(self.list_obj, train.y is not None)
        self.list_metric = self._metrics(
            objectives if list_metric is None else list_metric, train.y is not None
        )
        k = mu.cluster_count(train, cluster_finder, self.seed, n_clusters)
        seed = mu.check_seed(self.seed)
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        self.trial_seeds_ = [(seed + i) % 2**32 for i in range(self.n_trials)]
        folder = Path(save_path) / train.get_name()
        run = folder
        index = 1
        while any(run.glob("result_*.csv")):
            index += 1
            run = folder / f"run-{index}"
        self.save_path = str(run)
        for model in models:
            for obj in objectives:
                group = {"optimizer": model.get_name(), "obj": obj, "n_clusters": k}
                rows = []
                for trial, trial_seed in enumerate(self.trial_seeds_, 1):
                    info = {**group, "trial": trial, "seed": trial_seed}
                    if verbose:
                        print(f"Running {info}")
                    optimizer = mu.make_optimizer(model)
                    problem = mu.KCentersClusteringProblem.create(train, k, obj, verbose)
                    start = time.perf_counter()
                    best = mu.solve(optimizer, problem, trial_seed, mode, n_workers, termination)
                    elapsed = time.perf_counter() - start
                    labels = problem.get_y_pred(train.X, best.solution)
                    metrics = problem.get_metrics(best.solution, self.list_metric)
                    row = {"time_run": elapsed, **metrics}
                    rows.append(row)
                    self._write(self.FILENAME_METRICS, {**info, **row})
                    self._write(
                        self.FILENAME_LABELS, {**info, "y_pred": self.HYPHEN_SYMBOL.join(map(str, labels))}
                    )
                    curve = self.HYPHEN_SYMBOL.join(map(str, optimizer.history.list_global_best_fit))
                    self._write(self.FILENAME_CONVERGENCES, {**info, "fitness": curve})
                frame = pd.DataFrame(rows)
                self._write(self.FILENAME_METRICS_MEAN, {**group, **frame.mean().to_dict()})
                self._write(
                    self.FILENAME_METRICS_STD,
                    {**group, **frame.std(ddof=1 if len(rows) > 1 else 0).to_dict()},
                )
        return self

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
        """
        All boxplots figures will be saved in the same folder of: {save_path}/{dataset_name}/

        Parameters
        ----------
        figure_size : list, tuple, np.ndarray, None, default=None
            The size for saved figures. `None` means it will automatically set for you.
            Or you can pass (width, height) of figure based on pixel (100px to 1500px)

        xlabel : str, default="Optimizer"
            The label for x coordinate of boxplot figures.

        list_ylabel : list, tuple, np.ndarray, None, default=None
            The label for y coordinate of boxplot figures. Each boxplot corresponding to each metric in list_metric parameter,
            therefor, if you wish to change to y label, you need to pass a list of string represent all metrics in order of list_metric.
            None means it will use the name of metrics as the label

        title : str, default="Boxplot of comparison models"
            The title of figures, it should be the same for all objectives since we have y coordinate already difference.

        show_legend : bool, default=True
            Show the legend or not. For boxplots we can turn on or off this option, but not for convergence chart.

        show_mean_only : bool, default=False
            You can show the mean value only or you can show all mean, std, median of the box by this parameter

        exts : list, tuple, np.ndarray, default=(".png", ".pdf")
            List of extensions of the figures. It is for multiple purposes such as latex (need ".pdf" format), word (need ".png" format).

        file_name : str, default="boxplot"
            The prefix for filenames that will be saved.
        """
        if type(figure_size) in (list, tuple, np.ndarray):
            if not (len(figure_size) == 2):
                raise ValueError(
                    "figure size should have length of 2 indicate width and height of the figure."
                )
        else:
            figure_size = self._get_figure_size(len(self.list_optimizer))
        if type(list_ylabel) in (list, tuple, np.ndarray):
            if len(list_ylabel) != len(self.list_metric):
                raise ValueError("list_ylabel should have the same length as list_metric.")
        else:
            list_ylabel = self.list_metric.copy()
        for idx_metric, metric in enumerate(self.list_metric):
            df = pd.read_csv(
                f"{self.save_path}/{self.FILENAME_METRICS}.csv", usecols=["optimizer", "obj", metric]
            )
            for idx_obj, obj in enumerate(self.list_obj):
                df_draw = df[df["obj"] == obj][["optimizer", metric]]
                export_boxplot_figures(
                    df_draw,
                    figure_size=figure_size,
                    xlabel=xlabel,
                    ylabel=f"{list_ylabel[idx_metric]} value",
                    title=title,
                    show_legend=show_legend,
                    show_mean_only=show_mean_only,
                    exts=exts,
                    file_name=f"{file_name}-{obj}-{metric}",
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
        """
        All convergence figures will be saved in the same folder of: {save_path}/{dataset_name}/

        Parameters
        ----------
        figure_size : list, tuple, np.ndarray, None, default=None
            The size for saved figures. `None` means it will automatically set for you.
            Or you can pass (width, height) of figure based on pixel (100px to 1500px)

        xlabel : str, default="Optimizer"
            The label for x coordinate of convergence figures.

        list_ylabel : list, tuple, np.ndarray, None, default=None
            The label for y coordinate of convergence figures. Each convergence corresponding to each objective in list_obj,
            therefor, if you wish to change to y label, you need to pass a list of string represent all objectives in order of list_obj.
            None means it will use the name of objectives as the label

        title : str, default="Convergence chart of comparison models"
            The title of figures, it should be the same for all objectives since we have y coordinate already difference.

        exts : list, tuple, np.ndarray, default=(".png", ".pdf")
            List of extensions of the figures. It is for multiple purposes such as latex (need ".pdf" format), word (need ".png" format).

        file_name : str, default="convergence"
            The prefix for filenames that will be saved.
        """
        if type(figure_size) in (list, tuple, np.ndarray):
            if not (len(figure_size) == 2):
                raise ValueError(
                    "figure size should have length of 2 indicate width and height of the figure."
                )
        else:
            figure_size = (700, 500)
            if len(self.list_optimizer) >= 7:
                figure_size = (850, 550)
        if type(list_ylabel) in (list, tuple, np.ndarray):
            if not (len(list_ylabel) == len(self.list_obj)):
                raise ValueError("list_ylabel should have the same length as list_obj.")
        else:
            list_ylabel = self.list_obj.copy()
        df = pd.read_csv(
            f"{self.save_path}/{self.FILENAME_CONVERGENCES}.csv",
            usecols=["optimizer", "obj", "trial", "fitness"],
            dtype={"fitness": str},
        )
        for idx_obj, obj in enumerate(self.list_obj):
            ## Draw convergence for single trial
            for idx_trial, trial in enumerate(range(self.n_trials)):
                df_draw = df[(df["obj"] == obj) & (df["trial"] == trial + 1)][["optimizer", "fitness"]]
                df_draw = df_draw.set_index("optimizer")
                dict_draw = df_draw.to_dict()["fitness"]
                for key, value in dict_draw.items():
                    dict_draw[key] = pd.Series(value.split(self.HYPHEN_SYMBOL), dtype=float)
                df_draw = pd.DataFrame(dict_draw)
                export_convergence_figures(
                    df_draw,
                    figure_size=figure_size,
                    xlabel=xlabel,
                    ylabel=f"{list_ylabel[idx_obj]} fitness value",
                    title=title,
                    exts=exts,
                    file_name=f"{file_name}-{obj}-{trial + 1}",
                    save_path=self.save_path,
                )
            ## Draw mean convergence of all trials
            df_draw = df[df["obj"] == obj][["optimizer", "fitness"]]
            mylist = df_draw.values.tolist()
            dict_mean = {}
            for idx, item in enumerate(mylist):
                if item[0] in dict_mean:
                    dict_mean[item[0]].append(np.array(item[1].split(self.HYPHEN_SYMBOL), dtype=float))
                else:
                    dict_mean[item[0]] = [np.array(item[1].split(self.HYPHEN_SYMBOL), dtype=float)]
            for key, value in dict_mean.items():
                dict_mean[key] = pd.DataFrame(value).mean(axis=0)
            df_draw = pd.DataFrame(dict_mean)
            export_convergence_figures(
                df_draw,
                figure_size=figure_size,
                xlabel=xlabel,
                ylabel=f"Average {obj} value",
                title=title,
                exts=exts,
                file_name=f"{file_name}-{obj}-mean",
                save_path=self.save_path,
            )
