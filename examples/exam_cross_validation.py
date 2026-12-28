"""Optimize the mean silhouette of held-out folds, then evaluate the untouched test split."""

from permetrics import ClusteringMetric

from metacluster import MhaCVClusteringTuner, get_dataset


def main():
    data = get_dataset("Iris")
    data.split_train_test(random_state=7)
    tuner = MhaCVClusteringTuner("OriginalGWO", {"epoch": 2, "pop_size": 8}, cv=3, seed=7)
    tuner.fit(data.X_train, max_clusters=5, verbose=False)
    print("Mean fold SI", tuner.best_score_)
    print("Test ARS", ClusteringMetric(y_true=data.y_test, y_pred=tuner.predict(data.X_test)).ARS())


if __name__ == "__main__":
    main()
