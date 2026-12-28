"""Optimize coordinates on training data with parallel candidate evaluations."""

from metacluster import MhaKCentersClustering, get_dataset


def main():
    data = get_dataset("aggregation")
    data.split_train_test(random_state=10)
    data.scale_splits()
    model = MhaKCentersClustering("OriginalGWO", {"epoch": 4, "pop_size": 12}, seed=10)
    model.fit(data, n_clusters=7, obj="SSEI", mode="thread", n_workers=2, verbose=False)
    print("Training convergence", model.convergence)
    print("Test assignments", model.predict(data.X_test))


if __name__ == "__main__":
    main()
