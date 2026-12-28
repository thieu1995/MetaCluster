import os

import pytest
from sklearn.datasets import make_blobs

from metacluster import Data


@pytest.fixture
def blobs():
    return Data(*make_blobs(n_samples=60, centers=3, cluster_std=0.45, random_state=14), name="toy")


@pytest.fixture
def search():
    return dict(optimizer="OriginalGWO", optimizer_paras={"epoch": 2, "pop_size": 8}, seed=0)


MODES = [
    ("single", None),
    ("swarm", None),
    ("thread", 2),
    pytest.param(
        "process",
        2,
        marks=pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="MEALPY needs three CPUs for two workers"),
    ),
]
