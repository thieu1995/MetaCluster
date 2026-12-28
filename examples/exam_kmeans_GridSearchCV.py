"""Use the same held-out silhouette criterion for a scikit-learn grid baseline."""

from permetrics import ClusteringMetric
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split


def silhouette(estimator, X):
    return ClusteringMetric(X=X, y_pred=estimator.predict(X)).SI()


def main():
    X, y = make_blobs(n_samples=300, centers=4, random_state=42)
    train, test, _, truth = train_test_split(X, y, random_state=42)
    search = GridSearchCV(
        KMeans(n_init=10, random_state=42),
        {"n_clusters": range(2, 7), "init": ["k-means++", "random"]},
        cv=KFold(3, shuffle=True, random_state=42),
        scoring=silhouette,
        error_score="raise",
    )
    search.fit(train)
    print(search.best_params_, "Test ARS", adjusted_rand_score(truth, search.predict(test)))


if __name__ == "__main__":
    main()
