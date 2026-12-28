"""Compare optimizers with identical inner folds and a final untouched test set."""

from mealpy import IntegerVar
from permetrics import ClusteringMetric
from sklearn.mixture import GaussianMixture

from metacluster import MetaCluster, MhaCVClusteringTuner, get_dataset


def main():
    data = get_dataset("Iris")
    data.split_train_test(random_state=7)
    optimizers = ["OriginalGWO", "OriginalWOA"]
    budget = {"epoch": 2, "pop_size": 8}
    cv = MhaCVClusteringTuner(cv=3, estimator=GaussianMixture())
    bounds = IntegerVar(lb=2, ub=5, name="n_components")
    run = MetaCluster(optimizers, [budget, budget], ["SI"], n_trials=2, seed=7)
    run.execute(data, clusterers={cv: {"mealpy_bound": bounds}}, verbose=False)

    # Select by the mean inner-fold objective. Test only the chosen optimizer.
    scores = run.results_.groupby("optimizer").best_score.mean()
    winner = scores.idxmax()
    final = MhaCVClusteringTuner(winner, budget, cv=3, estimator=GaussianMixture(), seed=7)
    final.fit(data, mealpy_bound=bounds, verbose=False)
    test = ClusteringMetric(y_true=data.y_test, y_pred=final.predict(data.X_test))
    print(scores, "Selected", winner, "Test ARS", test.ARS())


if __name__ == "__main__":
    main()
