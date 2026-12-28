"""Learn a feature subset and the mixture component count in a single search."""

from sklearn.mixture import GaussianMixture

from metacluster import MhaFeatureSelectionTuner, get_dataset


def main():
    data = get_dataset("Wine")
    data.split_train_val_test(random_state=7)
    data.scale_splits(method="StandardScaler")
    model = MhaFeatureSelectionTuner(
        "OriginalGWO", {"epoch": 3, "pop_size": 12}, seed=7, estimator=GaussianMixture()
    )
    model.fit(data.X_train, X_val=data.X_val, max_clusters=5, verbose=False)
    print("Selected columns", model.selected_features_)
    print("Components", model.best_parameters["n_components"])
    print("Test assignments", model.predict(data.X_test))


if __name__ == "__main__":
    main()
