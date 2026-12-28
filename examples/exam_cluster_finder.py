"""Estimate K from features alone, without training or test labels."""

from metacluster import Data, MhaKCentersClustering, get_dataset


def main():
    data = Data(get_dataset("Iris").X)
    data.split_train_test(random_state=7)
    data.scale_splits()
    model = MhaKCentersClustering("OriginalWOA", {"epoch": 3, "pop_size": 10}, seed=7)
    model.fit(data, cluster_finder="silhouette", verbose=False)
    print("Estimated K", len(model.cluster_centers_))
    print("Test assignments", model.predict(data.X_test))


if __name__ == "__main__":
    main()
