"""Use validation predictions to select K and report test performance once."""

from permetrics import ClusteringMetric

from metacluster import MhaKMeansTuner, get_dataset


def main():
    data = get_dataset("Iris")
    data.split_train_val_test(random_state=10)
    data.scale_splits(method="StandardScaler")
    tuner = MhaKMeansTuner("OriginalWOA", {"epoch": 3, "pop_size": 10}, seed=10)
    tuner.fit(data.X_train, max_clusters=5, obj="SI", X_val=data.X_val, verbose=False)
    labels = tuner.predict(data.X_test)
    print(tuner.best_parameters, "Validation SI", tuner.best_score_)
    print("Test ARS", ClusteringMetric(y_true=data.y_test, y_pred=labels).ARS())


if __name__ == "__main__":
    main()
