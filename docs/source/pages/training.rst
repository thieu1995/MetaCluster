🧪 Training and evaluation
==========================

Search spaces and metrics
-------------------------

All tuners accept a MEALPY optimizer name or instance, a dictionary of
optimizer parameters and an integer seed. The preset bounds are replaced
when you pass ``mealpy_bound``. Match each variable name to a parameter
reported by the estimator's ``get_params()``. A candidate must produce at
least two non-noise groups and fewer groups than non-noise samples. If the
entire search is invalid, adjust the data, objective or bounds.

.. code-block:: python

   from mealpy import IntegerVar
   from sklearn.cluster import Birch
   from metacluster import MhaClusteringTuner, get_dataset

   data = get_dataset("Iris")
   search = MhaClusteringTuner(
       "OriginalGWO", {"epoch": 3, "pop_size": 10},
       estimator=Birch(threshold=0.25), seed=17,
   )
   bound = IntegerVar(lb=2, ub=5, name="n_clusters")
   labels = search.fit_predict(data.X, mealpy_bound=bound, obj="SI", verbose=False)

PerMetrics 2.2 provides 23 internal and 27 external scores. Query the installed
registry for current names and directions. For example, maximize silhouette
(``SI``) or minimize Davies–Bouldin (``DBI``). Within-cluster squared error
(``SSEI``) tends to favor larger K. Prefer a separation measure when comparing
different values of K. DBSCAN uses ``DBCVI`` by default, keeping noise in the
total sample count. Other internal objectives discard noise rows.

.. code-block:: python

   from metacluster import MhaClusteringTuner, MetaCluster

   objectives = MhaClusteringTuner.get_support("obj", verbose=False)
   metrics = MetaCluster.get_support("metrics", verbose=False)
   print(objectives["SI"], metrics["DBI"])

External scores such as adjusted Rand (``ARS``) require reference labels.
Using them as objectives in ``MetaCluster`` is supervised model selection.
For a fully unsupervised center search, omit y and specify ``n_clusters`` or
a ``cluster_finder``. Without explicit K, available training labels determine
K before a finder is considered.

Data, holdouts and folds
------------------------

Pass a ``Data`` object directly to any built-in search. An unsplit object uses
all feature rows. After a split, predictive tuners use ``X_train`` for fitting
and a stored ``X_val`` for selection. Transductive models, direct center and
medoid searches only fit training rows. The cross-validation tuner creates
folds within training rows and leaves both outer holdouts alone.
``set_train_test(..., X_val=..., y_val=...)`` also accepts manual splits.
Keep separate unscaled data for cross-validation. A Data object previously
transformed by ``scale_splits`` is rejected by the CV tuner to avoid leakage.
Array-based calls remain supported.

* Use ``split_train_val_test`` for a single holdout. Both fractions refer to
  the full dataset. Optional stratification accepts the label array.
  ``scale_splits`` fits a scaler on training rows only and preserves the
  original matrix. Keep the scaler for future predictions.
* Pass ``X_train`` and optionally ``X_val`` to an estimator tuner. Candidates
  fit only on training rows. Their validation predictions determine the
  objective. The winner is refit on the same training rows.
* For cross-validation, pass raw training rows to ``MhaCVClusteringTuner``.
  It uses a single set of shuffled splits for all candidates. Each fold fits
  its own scaler on the training portion and scores the validation portion.
  The winning pipeline is then refit on the full training split.
* Keep test rows out of search, scaling, cluster-count selection and model
  comparisons. Evaluate the selected model on the test set once. Use explicit
  temporal or grouped splits when shuffling would mix related observations.

.. literalinclude:: ../../../examples/exam_cross_validation.py
   :language: python

Structural search
-----------------

``MhaFeatureSelectionTuner`` adds a binary feature mask to the parameter
search. The estimator sees selected columns. All masks are evaluated in the
same original feature space so removing dimensions cannot directly reduce
the error being compared. Pass full-width rows to the winning pipeline.

.. literalinclude:: ../../../examples/exam_feature_selection.py
   :language: python

``MhaKMedoidsClustering`` ranks distinct training rows and selects K
representatives. Its default objective sums the distances to the nearest
representative. ``medoid_indices_`` refers to positions in the training
matrix passed to fit.

.. literalinclude:: ../../../examples/exam_kmedoids.py
   :language: python

Reproducibility and execution
-----------------------------

A fixed integer seed, including zero, controls MEALPY, cluster finders,
folds and unset estimator random states. An explicitly configured estimator
random state takes precedence. Set the data split's ``random_state``
separately. Use ``seed=None`` for nondeterministic runs.

* ``single`` updates agents sequentially. ``swarm`` evaluates a generation
  sequentially before updating it.
* ``thread`` and ``process`` parallelize candidate evaluation within an
  optimizer. Set ``n_workers`` only for these modes. MEALPY applies system
  limits and some optimizers support sequential execution only.
* With processes use a picklable estimator and put training inside
  ``if __name__ == "__main__":``. Limit nested BLAS and OpenMP threads if
  running multiple workers.
* Repeat with the same mode, worker count, versions, data order and
  termination budget. Different update rules, numerical libraries, custom
  randomness or time limits can change results. MEALPY 3.1 may still display
  a progress bar with ``verbose=False``. Set ``TQDM_DISABLE=1`` before import
  to suppress it.

Repeated experiments and plots
------------------------------

``MetaCluster.execute`` compares center searches sequentially across
optimizers, objectives and trials. Trial seeds start at the supplied seed
and increment modulo 2**32. Every optimizer and objective uses the same
trial sequence. When a Data object has splits, the experiment and
``MhaKCentersClustering.fit`` use only its training rows.

.. literalinclude:: ../../../examples/exam_MetaCluster.py
   :language: python

Inspect ``experiment.save_path`` for the output directory. New experiments
preserve existing results in separate run folders. The metrics CSV reports
elapsed seconds for the optimizer and trial scores. Mean and standard
deviation files aggregate each optimizer and objective. The labels and
convergence files store arrays separated by equals signs.

.. code-block:: python

   from pathlib import Path
   import numpy as np
   import pandas as pd

   df = pd.read_csv(Path(experiment.save_path) / "result_convergences.csv", dtype={"fitness": str})
   row = df.query("optimizer == 'FBIO' and obj == 'SI' and trial == 1").iloc[0]
   curve = np.fromstring(row["fitness"], sep="=")

Matplotlib exports PNG, PDF or SVG directly. Use ``exts=(".html",)`` for a
self-contained SVG and expandable table of values. This replaces Plotly's
interactive zoom and hover. No browser is needed for export.

.. image:: /_static/images/boxplot-BHI-DBI.png
   :width: 46%
   :alt: Boxplot of Davies–Bouldin scores across optimizers

.. image:: /_static/images/convergence-BHI-1.png
   :width: 52%
   :alt: Comparison of objective values over repeated epochs
