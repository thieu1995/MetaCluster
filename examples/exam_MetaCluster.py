"""Compare center optimizers and save standalone HTML figures without a browser dependency."""

from metacluster import MetaCluster, get_dataset


def main():
    data = get_dataset("Iris")
    data.X, _ = data.scale(data.X, method="StandardScaler")
    experiment = MetaCluster(
        list_optimizer=["OriginalFBIO", "OriginalGWO", "OriginalSMA"],
        list_paras=[{"name": name, "epoch": 3, "pop_size": 10} for name in ("FBIO", "GWO", "SMA")],
        list_obj=["SSEI", "SI"],
        n_trials=2,
        seed=44,
    )
    experiment.execute(data, n_clusters=3, list_metric=["DBI", "ARS"], verbose=False)
    experiment.save_boxplots(exts=(".html",))
    experiment.save_convergences(exts=(".html",))
    print("Results saved in", experiment.save_path, "using seeds", experiment.trial_seeds_)


if __name__ == "__main__":
    main()
