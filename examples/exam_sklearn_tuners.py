"""Compare predictive and transductive clusterers."""

from metacluster import (
    MhaAgglomerativeClusteringTuner,
    MhaDBSCANTuner,
    MhaGaussianMixtureTuner,
    MhaMiniBatchKMeansTuner,
    MhaSpectralClusteringTuner,
    get_dataset,
)


def main():
    data = get_dataset("Iris")
    data.split_train_val_test(random_state=7)
    data.scale_splits(method="StandardScaler")
    for tuner in (
        MhaGaussianMixtureTuner,
        MhaMiniBatchKMeansTuner,
    ):
        model = tuner("OriginalGWO", {"epoch": 2, "pop_size": 8}, seed=7)
        model.fit(data.X_train, X_val=data.X_val, max_clusters=5, verbose=False)
        print(tuner.__name__, model.best_parameters, model.best_score_, model.predict(data.X_test))

    # Transductive models only label the rows they fit.
    for tuner in (
        MhaAgglomerativeClusteringTuner,
        MhaDBSCANTuner,
        MhaSpectralClusteringTuner,
    ):
        model = tuner("OriginalGWO", {"epoch": 2, "pop_size": 8}, seed=7)
        labels = model.fit_predict(data.X_train, max_clusters=5, verbose=False)
        print(tuner.__name__, model.best_parameters, model.best_score_, set(labels))


if __name__ == "__main__":
    main()
