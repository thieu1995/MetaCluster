"""Compare two optimizers on three models using the same validation rows."""

from metacluster import (
    MetaCluster,
    MhaFeatureSelectionTuner,
    MhaGaussianMixtureTuner,
    MhaMiniBatchKMeansTuner,
    get_dataset,
)


def main():
    data = get_dataset("Iris")
    data.split_train_val_test(random_state=7)
    data.scale_splits(method="StandardScaler")
    run = MetaCluster(
        list_optimizer=["OriginalGWO", "OriginalWOA"],
        list_paras=[{"epoch": 2, "pop_size": 8}, {"epoch": 2, "pop_size": 8}],
        list_obj=["SI"],
        n_trials=2,
        seed=7,
    )
    run.execute(
        data,
        clusterers={
            MhaMiniBatchKMeansTuner: {"max_clusters": 5},
            MhaGaussianMixtureTuner: {"max_clusters": 4},
            MhaFeatureSelectionTuner: {"max_clusters": 5},
        },
        evaluation="validation",
        list_metric=["SI", "DBI"],
        verbose=False,
    )
    print(run.results_.groupby(["clusterer", "optimizer"])[["SI", "DBI", "time_run"]].mean())
    run.save_boxplots(exts=(".png",))
    run.save_convergences(exts=(".svg",))
    print("Results saved in", run.save_path)


if __name__ == "__main__":
    main()
