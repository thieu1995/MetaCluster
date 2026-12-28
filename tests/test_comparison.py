import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mealpy import IntegerVar
from permetrics import ClusteringMetric
from sklearn.cluster import Birch

from metacluster import (
    MetaCluster,
    MhaAgglomerativeClusteringTuner,
    MhaClusteringTuner,
    MhaCVClusteringTuner,
    MhaDBSCANTuner,
    MhaFeatureSelectionTuner,
    MhaGaussianMixtureTuner,
    MhaKCentersClustering,
    MhaKMeansTuner,
    MhaKMedoidsClustering,
    MhaMiniBatchKMeansTuner,
    MhaSpectralClusteringTuner,
)


def experiment(objectives=None, trials=1):
    return MetaCluster(
        ["OriginalGWO", "OriginalWOA"],
        [{"epoch": 1, "pop_size": 8}, {"epoch": 2, "pop_size": 8}],
        objectives,
        n_trials=trials,
        seed=0,
    )


def test_all_models_and_optimizers_use_shared_trials(blobs, tmp_path):
    generic = MhaClusteringTuner(estimator=Birch(threshold=0.1))
    cv = MhaCVClusteringTuner(cv=2)
    spaces = {
        MhaKCentersClustering: {"n_clusters": 3},
        MhaKMedoidsClustering: {"n_clusters": 3, "metric": "manhattan"},
        MhaKMeansTuner: {"max_clusters": 4},
        MhaMiniBatchKMeansTuner: {"max_clusters": 4},
        MhaGaussianMixtureTuner: {"max_clusters": 4},
        MhaAgglomerativeClusteringTuner: {"max_clusters": 4},
        MhaDBSCANTuner: {},
        MhaSpectralClusteringTuner: {"max_clusters": 4},
        MhaFeatureSelectionTuner: {"max_clusters": 4},
        generic: {"mealpy_bound": IntegerVar(lb=2, ub=4, name="n_clusters")},
        cv: {"max_clusters": 4},
    }
    run = experiment(trials=2)
    run.execute(blobs, clusterers=spaces, list_metric=["SI", "ARS"], save_path=tmp_path, verbose=False)
    assert set(run.clusterers_) == set(run.get_support("clusterer", False))
    assert generic.best_estimator is cv.best_estimator is None
    assert spaces[MhaKCentersClustering] == {"n_clusters": 3}
    assert len(run.results_) == len(spaces) * 2 * 2
    assert set(run.results_.obj) == {"SSEI", "inertia", "SI", "DBCVI"}
    keys = ["clusterer", "optimizer", "obj"]
    for filename in ("result_metrics", "result_labels", "result_convergences"):
        df = pd.read_csv(Path(run.save_path) / f"{filename}.csv")
        assert not df.duplicated(keys + ["trial"]).any()
        assert df.groupby(keys).seed.apply(list).tolist() == [[0, 1]] * (2 * len(spaces))
    for stat in ("mean", "std"):
        summary = pd.read_csv(Path(run.save_path) / f"result_metrics_{stat}.csv").set_index(keys)
        expected = getattr(run.results_.groupby(keys).SI, stat)()
        np.testing.assert_allclose(summary.loc[expected.index, "SI"], expected, atol=1e-12)
    medoids = run.results_.query("clusterer == 'MhaKMedoidsClustering'")
    assert all(len(json.loads(value)["medoid_indices"]) == 3 for value in medoids.best_parameters)
    density = run.results_.query("clusterer == 'MhaDBSCANTuner'")
    assert (density.n_clusters >= 2).all()
    assert np.isfinite(density.best_score).all()


def test_holdout_matches_direct_fit_and_isolates_test(blobs, tmp_path):
    blobs.split_train_val_test(stratify=blobs.y)
    run = experiment(["SI"])
    settings = dict(
        clusterers=[MhaGaussianMixtureTuner, MhaCVClusteringTuner(cv=2)],
        evaluation="validation",
        list_metric=["SI", "ARS"],
        save_path=tmp_path,
        verbose=False,
    )
    run.execute(blobs, **settings)
    frame = run.results_.drop(columns="time_run")
    assert set(frame.selection) == {"cv", "validation"}
    assert set(frame.evaluation) == {"validation"}
    direct = MhaGaussianMixtureTuner("OriginalGWO", {"epoch": 1, "pop_size": 8}, seed=0)
    direct.fit(blobs, obj="SI", verbose=False)
    assert direct.best_score_ == pytest.approx(frame.best_score.iloc[0])
    assert frame.SI.iloc[0] == pytest.approx(frame.best_score.iloc[0])
    predicted = direct.predict(blobs.X_val)
    assert frame.ARS.iloc[0] == pytest.approx(ClusteringMetric(y_true=blobs.y_val, y_pred=predicted).ARS())
    labels = pd.read_csv(Path(run.save_path) / "result_labels.csv").y_pred
    np.testing.assert_array_equal(np.fromstring(labels.iloc[0], dtype=int, sep="="), predicted)
    blobs.X_test[:] = np.nan
    run.execute(blobs, **settings)
    pd.testing.assert_frame_equal(run.results_.drop(columns="time_run"), frame)


def test_separate_plots_per_objective_and_clusterer(blobs, tmp_path):
    run = experiment(["SI", "DBI"])
    run.execute(
        blobs,
        clusterers=["MhaKMeansTuner", MhaGaussianMixtureTuner],
        list_metric=["SI"],
        save_path=tmp_path,
        mode="thread",
        n_workers=2,
        verbose=False,
    )
    run.save_boxplots(exts=(".png",))
    run.save_convergences(exts=(".svg",))
    files = {f.name for f in Path(run.save_path).iterdir()}
    for name in run.clusterers_:
        for obj in run.objectives_:
            assert f"boxplot-{name}-{obj}-SI.png" in files
            assert f"convergence-{name}-{obj}-1.svg" in files
            assert f"convergence-{name}-{obj}-mean.svg" in files


def test_bad_comparisons_fail_before_first_trial(blobs, tmp_path):
    blobs.split_train_val_test()
    cases = [
        (["ARS"], [MhaKCentersClustering, MhaKMeansTuner], "train"),
        (["SI"], [MhaKMeansTuner, MhaDBSCANTuner], "validation"),
        (["SI"], {MhaKMeansTuner: {"seed": 100}}, "train"),
        (["SI"], [MhaKMeansTuner, "unknown"], "train"),
        (["SI"], [], "train"),
        (["SI"], [MhaGaussianMixtureTuner], "test"),
        (["inertia"], MhaKMeansTuner, "train"),
    ]
    for objectives, models, evaluation in cases:
        with pytest.raises(ValueError):
            experiment(objectives).execute(
                blobs, clusterers=models, evaluation=evaluation, save_path=tmp_path
            )
    assert not list(tmp_path.iterdir())
