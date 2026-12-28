"""Find real training points that represent clusters."""

from metacluster import MhaKMedoidsClustering, get_dataset


def main():
    data = get_dataset("Iris")
    data.split_train_test(random_state=7)
    data.scale_splits(method="StandardScaler")
    model = MhaKMedoidsClustering("OriginalGWO", {"epoch": 5, "pop_size": 10}, seed=7)
    model.fit(data.X_train, n_clusters=3, metric="manhattan", verbose=False)
    print("Training row indices", model.medoid_indices_)
    print("Total training distance", model.inertia_)
    print("Test assignments", model.predict(data.X_test))


if __name__ == "__main__":
    main()
