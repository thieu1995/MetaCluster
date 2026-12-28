
<p align="center">
<img style="max-width:100%;" src="https://thieu1995.github.io/post/2023-08/MetaCluster-01.png" alt="MetaCluster"/>
</p>

---

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/MetaCluster.svg?logo=github)](https://github.com/thieu1995/metacluster/releases)
[![Wheel](https://img.shields.io/pypi/wheel/metacluster.svg)](https://pypi.org/project/metacluster/)
[![PyPI version](https://badge.fury.io/py/metacluster.svg)](https://badge.fury.io/py/metacluster)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/metacluster.svg)
![PyPI - Status](https://img.shields.io/pypi/status/metacluster.svg)
[![Downloads](https://static.pepy.tech/badge/MetaCluster)](https://pepy.tech/projects/metacluster)
[![Tests & Publishes to PyPI](https://github.com/thieu1995/metacluster/actions/workflows/publish-package.yaml/badge.svg)](https://github.com/thieu1995/metacluster/actions/workflows/publish-package.yaml)
![GitHub Release Date](https://img.shields.io/github/release-date/thieu1995/metacluster.svg)
[![Documentation Status](https://readthedocs.org/projects/metacluster/badge/?version=latest)](https://metacluster.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
![GitHub contributors](https://img.shields.io/github/contributors/thieu1995/metacluster.svg)
[![GitTutorial](https://img.shields.io/badge/PR-Welcome-%23FF8300.svg?)](https://git-scm.com/book/en/v2/GitHub-Contributing-to-a-Project)
[![Software DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.8214539-blue?logo=zenodo)](https://doi.org/10.5281/zenodo.8214539)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/thieu1995/MetaCluster/blob/master/LICENSE)


MetaCluster is the largest open-source nature-inspired optimization (Metaheuristic Algorithms) library for 
clustering problem in Python

* **Free software:** GNU General Public License (GPL) V3 license
* **Core classes** include `MetaCluster`, `MhaKCentersClustering`, and `MhaKMeansTuner`. See [new tuners and training methods](#new-in-140) below.
* **Total nature-inspired metaheuristic optimizers (Metaheuristic Algorithms)**: > 200 optimizers
* **Total objective functions (as fitness)**: 23 internal objectives and 27 label-based objectives in PerMetrics 2.2
* **Total supported datasets**: 48 datasets from Scikit learn, UCI, ELKI, KEEL...
* **Total performance metrics**: 50 metrics in PerMetrics 2.2
* **Total different way of detecting the K value**: >= 10 methods
* **Documentation:** [1.4.0 development guides](https://github.com/thieu1995/MetaCluster/tree/dev/1.4.0/docs/source/pages) · [Published documentation](https://metacluster.readthedocs.io/en/latest/)
* **Python versions:** >= 3.8
* **Dependencies:** numpy, scipy, scikit-learn, pandas, mealpy >= 3.1.0, permetrics >= 2.2.0, matplotlib >= 3.6



# Citation Request

Cite the [MetaCluster paper](https://doi.org/10.1016/j.softx.2023.101597) and the [MEALPY paper](https://doi.org/10.1016/j.sysarc.2023.102871). The [Zenodo software DOI](https://doi.org/10.5281/zenodo.8214539) covers all archived MetaCluster releases.

```code
@article{VanThieu2023,
  author = {Van Thieu,  Nguyen and Oliva,  Diego and Pérez-Cisneros,  Marco},
  title = {MetaCluster: An open-source Python library for metaheuristic-based clustering problems},
  journal = {SoftwareX},
  year = {2023},
  pages = {101597},
  volume = {24},
  DOI = {10.1016/j.softx.2023.101597},
}

@article{van2023mealpy,
  title={MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal={Journal of Systems Architecture},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.sysarc.2023.102871}
}
```


# Installation

* Install the [current PyPI release](https://pypi.org/project/metacluster/):
```bash
$ pip install metacluster
```

After installation, check the version:
```bash
$ python
>>> import metacluster
>>> metacluster.__version__
```

### New in 1.4.0

To try the development version, run `python -m pip install "git+https://github.com/thieu1995/MetaCluster.git@dev/1.4.0"`.

* 🎯 Tune MiniBatchKMeans, GaussianMixture, AgglomerativeClustering, SpectralClustering and DBSCAN, or pass a scikit-learn estimator to `MhaClusteringTuner`.
* 🧩 Learn representative samples with `MhaKMedoidsClustering` or jointly select columns and parameters with `MhaFeatureSelectionTuner`.
* 🧪 Use `MhaCVClusteringTuner` for fold-wise validation or pass a validation set to a predictive tuner.

#### Select Gaussian mixture parameters on validation rows

```python
from metacluster import MhaGaussianMixtureTuner, get_dataset

data = get_dataset("Iris")
data.split_train_val_test(random_state=7)
data.scale_splits(method="StandardScaler")
model = MhaGaussianMixtureTuner("OriginalGWO", {"epoch": 3, "pop_size": 10}, seed=7)
model.fit(data, max_clusters=5, obj="SI", verbose=False)
labels = model.predict(data.X_test)
```

#### Compare two optimizers on two clusterers

```python
from metacluster import MetaCluster, MhaKMeansTuner, MhaGaussianMixtureTuner, get_dataset

data = get_dataset("Iris")
data.split_train_val_test(random_state=7)
data.scale_splits(method="StandardScaler")
budget = {"epoch": 3, "pop_size": 10}
run = MetaCluster(["OriginalGWO", "OriginalWOA"], [budget, budget], ["SI"], n_trials=2, seed=7)
run.execute(
    data, clusterers=[MhaKMeansTuner, MhaGaussianMixtureTuner],
    evaluation="validation", list_metric=["SI", "DBI"], verbose=False,
)
print(run.results_.groupby(["clusterer", "optimizer"])[["SI", "DBI"]].mean())
```

See the [comparison guide](https://github.com/thieu1995/MetaCluster/blob/dev/1.4.0/docs/source/pages/comparisons.rst) for per-model search spaces, paired seeds and CSV outputs.

#### Tune with cross-validation

```python
from metacluster import MhaCVClusteringTuner, get_dataset

data = get_dataset("Iris")
data.split_train_test(random_state=7)
model = MhaCVClusteringTuner("OriginalGWO", {"epoch": 3, "pop_size": 10}, cv=3, seed=7)
model.fit(data, max_clusters=5, verbose=False)  # Each fold fits its own scaler.
print(model.best_score_, model.predict(data.X_test))
```

#### Learn representative rows or select features

```python
from metacluster import MhaFeatureSelectionTuner, MhaKMedoidsClustering, get_dataset

data = get_dataset("Wine")
data.split_train_val_test(random_state=7)
data.scale_splits(method="StandardScaler")
budget = {"epoch": 3, "pop_size": 10}
medoids = MhaKMedoidsClustering("OriginalGWO", budget, seed=7)
medoids.fit(data, n_clusters=3, metric="manhattan", verbose=False)
selector = MhaFeatureSelectionTuner("OriginalGWO", budget, seed=7)
selector.fit(data, max_clusters=4, verbose=False)
print(medoids.medoid_indices_, selector.selected_features_)
```

#### Find dense regions and noise

```python
from metacluster import MhaDBSCANTuner, get_dataset

data = get_dataset("Iris")
X, _ = data.scale(data.X, method="StandardScaler")
model = MhaDBSCANTuner("OriginalGWO", {"epoch": 3, "pop_size": 10}, seed=7)
labels = model.fit_predict(X, verbose=False)
print(model.best_parameters, "Noise points", (labels == -1).sum())
```

For DBSCAN, agglomerative and spectral clustering, use `fit_predict(X)` or `labels_` on the fitted rows.
The [examples](https://github.com/thieu1995/MetaCluster/tree/dev/1.4.0/examples) cover each training method.

### Examples

We implement a dedicated Github repository for examples at [MetaCluster_examples](https://github.com/thieu1995/MetaCluster_examples)

Let's go through some basic examples from here:

#### 1. First, load dataset. You can use the available datasets from MetaCluster:

```python
# Load available dataset from MetaCluster
from metacluster import get_dataset

# Try unknown data
get_dataset("unknown")
# An unknown name lists the available datasets.

data = get_dataset("Iris")
```

* Or you can load your own dataset 

```python
import pandas as pd
from metacluster import Data

# load X and y
# Convert the table to a NumPy array with one row per sample.
dataset = pd.read_csv('your_dataset.csv', index_col=0).values  # Replace with your CSV path
X, y = dataset[:, 0:-1], dataset[:, -1]
data = Data(X, y, name="my-dataset")
```

#### 2. Next, scale your features

For a single in-sample experiment, choose one of the following scalers. For held-out evaluation, split first and use `scale_splits()` as shown above.

```python
# MinMaxScaler 
data.X, scaler = data.scale(data.X, method="MinMaxScaler", feature_range=(0, 1))

# StandardScaler 
data.X, scaler = data.scale(data.X, method="StandardScaler")

# MaxAbsScaler 
data.X, scaler = data.scale(data.X, method="MaxAbsScaler")

# RobustScaler 
data.X, scaler = data.scale(data.X, method="RobustScaler")

# Normalizer 
data.X, scaler = data.scale(data.X, method="Normalizer", norm="l2")   # "l1" or "l2" or "max"
```


#### 3. Next, select Metaheuristic Algorithm, Its parameters, list of objectives, and list of performance metrics 

```python
list_optimizer = ["OriginalFBIO", "OriginalGWO", "OriginalSMA"]
list_paras = [
    {"name": "FBIO", "epoch": 10, "pop_size": 30},
    {"name": "GWO", "epoch": 10, "pop_size": 30},
    {"name": "SMA", "epoch": 10, "pop_size": 30}
]
list_obj = ["SI", "RSI"]
list_metric = ["BHI", "DBI", "DI", "CHI", "SSEI", "NMIS", "HS", "CS", "VMS", "HGS"]
```

You can check all supported metaheuristic algorithms from: https://github.com/thieu1995/mealpy.
All supported clustering objectives and metrics from: https://github.com/thieu1995/permetrics.

If you don't want to read the documents, you can print out all supported information by:

```python
from metacluster import MetaCluster 

# Get all supported methods and print them out
MetaCluster.get_support(name="all")
```


#### 4. Next, create an instance of MetaCluster class and run it.

```python
model = MetaCluster(list_optimizer=list_optimizer, list_paras=list_paras, list_obj=list_obj, n_trials=3, seed=10)

model.execute(data=data, cluster_finder="elbow", list_metric=list_metric, save_path="history", verbose=False)

model.save_boxplots()
model.save_convergences()
```

As you can see, you can define different datasets and using the same model to run it. 
Remember to set the name to your dataset, because the folder that hold your results is the name of your dataset.
Each trial records its own seed in the CSV outputs. Matplotlib exports PNG, PDF and SVG without Chrome. Use `exts=(".html",)` for a standalone chart with an expandable data table.


# Support 

### Official links (questions, problems)

* Official source code repo: https://github.com/thieu1995/metacluster
* Official document: https://metacluster.readthedocs.io/
* Download releases: https://pypi.org/project/metacluster/
* Issue tracker: https://github.com/thieu1995/metacluster/issues
* Notable changes log: https://github.com/thieu1995/metacluster/blob/master/ChangeLog.md
* Official chat group: https://t.me/+fRVCJGuGJg1mNDg1

* This project also related to our another projects which are optimization and machine learning. Check it here:
    * https://github.com/thieu1995/metaheuristics
    * https://github.com/thieu1995/mealpy
    * https://github.com/thieu1995/mafese
    * https://github.com/thieu1995/pfevaluator
    * https://github.com/thieu1995/opfunu
    * https://github.com/thieu1995/enoppy
    * https://github.com/thieu1995/permetrics
    * https://github.com/thieu1995/IntelELM
    * https://github.com/thieu1995/MetaPerceptron
    * https://github.com/thieu1995/GrafoRVFL
    * https://github.com/aiir-team


### Supported links 

```code
1. https://jtemporal.com/kmeans-and-elbow-method/
2. https://medium.com/@masarudheena/4-best-ways-to-find-optimal-number-of-clusters-for-clustering-with-python-code-706199fa957c
3. https://github.com/minddrummer/gap/blob/master/gap/gap.py
4. https://doi.org/10.1080/03610927408827101
5. https://doi.org/10.1016/j.engappai.2018.03.013
6. https://github.com/tirthajyoti/Machine-Learning-with-Python/blob/master/Clustering-Dimensionality-Reduction/Clustering_metrics.ipynb
7. https://elki-project.github.io/
8. https://sci2s.ugr.es/keel/index.php
9. https://archive.ics.uci.edu/datasets
10. https://matplotlib.org/stable/gallery/statistics/boxplot_demo.html
11. https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html
```
