from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mealpy import GWO
from permetrics import ClusteringMetric

from metacluster import Data, MetaCluster, MhaKCentersClustering, MhaKMeansTuner
from tests.conftest import MODES


@pytest.mark.parametrize("mode,workers", MODES)
def test_seeded_modes(blobs, search, mode, workers):
    model = MhaKCentersClustering(**search)
    kwargs = dict(verbose=False, mode=mode, n_workers=workers, termination={"max_epoch": 1})
    model.fit(blobs, **kwargs)
    assert model.optimizer.mode == mode
    first = model.cluster_centers_.copy()
    assert len(model.convergence) == 1
    model.fit(blobs, **kwargs)
    np.testing.assert_allclose(first, model.cluster_centers_)
    np.testing.assert_array_equal(model.predict(blobs.X), model.labels_)
    assert model.best_score_ == pytest.approx(ClusteringMetric(X=blobs.X, y_pred=model.labels_).SSEI())


def test_independent_repeatable_trials_and_csv(blobs, tmp_path):
    blobs.split_train_val_test()
    params = {"name": "grey", "epoch": 1}
    opt = GWO.OriginalGWO(epoch=3, pop_size=8)
    model = MetaCluster([opt, "OriginalWOA"], [params, {"epoch": 2, "pop_size": 8}], ["BHI"], 2, seed=0)
    for i in range(2):
        model.execute(blobs, list_metric=["SSEI", "ARS"], save_path=tmp_path, verbose=False)
        path = Path(model.save_path)
        frame = pd.read_csv(path / "result_metrics.csv")
        assert frame.seed.tolist() == [0, 1, 0, 1]
        assert frame.time_run.between(0, 60).all()
        assert len(pd.read_csv(path / "result_labels.csv").y_pred[0].split("=")) == len(blobs.X_train)
        result = frame.drop(columns="time_run")
        if i == 0:
            previous = result
        else:
            pd.testing.assert_frame_equal(previous, result)
    assert params == {"name": "grey", "epoch": 1}
    assert opt.epoch == 3 and opt.problem is None
    model.save_boxplots(list_ylabel=["error", "agreement"], exts=(".html",))
    model.save_convergences(exts=(".html",))
    assert len(list(path.glob("*.html"))) == 5


def test_metric_registry_and_reference_labels(blobs, tmp_path):
    assert set(MetaCluster.get_support("metrics", False)) == set(ClusteringMetric.SUPPORT)
    assert {"DBCVI", "SI", "GPI"} <= MhaKMeansTuner.get_support("obj", False).keys()
    assert "MIS" not in MhaKMeansTuner.get_support("obj", False)
    model = MetaCluster(["OriginalGWO"], [{"epoch": 1, "pop_size": 8}], ["MIS"], 1)
    with pytest.raises(ValueError, match="reference labels"):
        model.execute(Data(blobs.X), save_path=tmp_path)
    model.execute(blobs, save_path=tmp_path, verbose=False)
    assert "MIS" in pd.read_csv(Path(model.save_path) / "result_metrics.csv")


def test_input_errors(blobs, search):
    model = MhaKCentersClustering(**search)
    with pytest.raises(ValueError, match="fit"):
        model.predict(blobs.X)
    for kwargs in (
        {"obj": "ARS"},
        {"obj": "typo"},
        {"mode": "bad"},
        {"n_workers": 2},
        {"mode": "thread", "n_workers": 1},
        {"n_clusters": 1},
    ):
        with pytest.raises(ValueError):
            model.fit(blobs, **kwargs)
    with pytest.raises(ValueError, match="seed"):
        model.set_seed(-1)


def test_all_registered_metrics_return_scalars(blobs):
    evaluator = ClusteringMetric(y_true=blobs.y, y_pred=np.roll(blobs.y, 1), X=blobs.X)
    results = evaluator.get_metrics_by_list_names(list(MetaCluster.SUPPORT["metrics"]))
    assert all(np.isfinite(value) for value in results.values())


def test_reject_unsupported_parallel_optimizer(blobs):
    model = MhaKCentersClustering("OriginalPSO", {"epoch": 1, "pop_size": 8})
    with pytest.raises(ValueError, match="parallel"):
        model.fit(blobs, mode="thread", n_workers=2)


def test_finder_and_train_only(blobs, search):
    blobs.split_train_val_test()
    blobs.y_train = None
    model = MhaKCentersClustering(**search).fit(blobs, cluster_finder="silhouette", verbose=False)
    first = model.cluster_centers_.copy()
    blobs.X_test[:] = -1e6
    blobs.X_val[:] = 1e6
    model.fit(blobs, cluster_finder="silhouette", verbose=False)
    np.testing.assert_array_equal(model.cluster_centers_, first)
    assert len(model.labels_) == len(blobs.X_train)


def test_unseeded_trial_can_be_replayed_with_recorded_seed(blobs, tmp_path):
    data = Data(blobs.X)
    experiment = MetaCluster(["OriginalGWO"], [{"epoch": 1, "pop_size": 8}], ["SSEI"], 1, seed=None)
    experiment.execute(data, save_path=tmp_path, verbose=False)
    first = pd.read_csv(Path(experiment.save_path) / "result_labels.csv")
    experiment.seed = int(first.seed.iloc[0])
    experiment.execute(data, save_path=tmp_path, verbose=False)
    pd.testing.assert_frame_equal(first, pd.read_csv(Path(experiment.save_path) / "result_labels.csv"))
