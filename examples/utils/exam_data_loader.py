"""Split aligned features and labels before fitting the scaler."""

from metacluster import get_dataset


def main():
    data = get_dataset("Arrhythmia")
    data.split_train_val_test(random_state=7)
    scaler = data.scale_splits()
    print(data.X_train.shape, data.X_val.shape, data.X_test.shape)
    print("Scaler fitted on", scaler.n_samples_seen_, "rows")


if __name__ == "__main__":
    main()
