🚀 Quick start
==============

Installation
------------

Use Python 3.8 or newer. Install the latest
`published package <https://pypi.org/project/metacluster/>`_ with pip.

.. code-block:: bash

   python -m pip install -U metacluster

To try the 1.4.0 development branch before release, run the following command.

.. code-block:: bash

   python -m pip install "git+https://github.com/thieu1995/MetaCluster.git@dev/1.4.0"

For local development, run these commands from the repository root in an isolated
Python 3.12 environment.

.. code-block:: bash

   python -m pip install -e ".[dev]" -r docs/requirements.txt
   python -m pytest
   python -m sphinx -W -b html docs/source docs/build/html

Choose a model
--------------

.. list-table::
   :header-rows: 1
   :widths: 37 43 20

   * - Class
     - Default search
     - New rows
   * - MhaKMeansTuner
     - K, initialization, algorithm and iteration limit
     - Yes
   * - MhaMiniBatchKMeansTuner
     - K, initialization and batch size
     - Yes
   * - MhaGaussianMixtureTuner
     - Components and covariance type
     - Yes
   * - MhaAgglomerativeClusteringTuner
     - K and linkage
     - No
   * - MhaSpectralClusteringTuner
     - K, RBF gamma and label assignment
     - No
   * - MhaDBSCANTuner
     - Neighborhood radius and minimum sample count
     - No
   * - MhaClusteringTuner
     - User-defined estimator and bounds
     - Depends on estimator
   * - MhaFeatureSelectionTuner
     - Binary column mask and estimator parameters
     - Depends on estimator
   * - MhaCVClusteringTuner
     - Mean score across held-out folds
     - Yes
   * - MhaKCentersClustering
     - Continuous center coordinates
     - Yes
   * - MhaKMedoidsClustering
     - Distinct training rows as representatives
     - Yes

Validation and test
-------------------

The following runnable example uses an internal score for model selection and
reference labels only for the final test report. Use a two-dimensional feature
matrix with one row per sample. For your own data, replace the loader with
``Data(X, y, name="experiment")`` or omit y for unlabeled data.

.. literalinclude:: ../../../examples/exam_MhaKMeansTuner.py
   :language: python

Cluster a single dataset
------------------------

Use ``fit_predict`` for algorithms without an out-of-sample prediction rule.
The returned labels correspond to the input rows. A DBSCAN label of -1 indicates
noise. These models reject ``X_val`` and calls to ``predict``.

.. code-block:: python

   from metacluster import MhaDBSCANTuner, get_dataset

   data = get_dataset("Iris")
   X, _ = data.scale(data.X, method="StandardScaler")
   model = MhaDBSCANTuner("OriginalGWO", {"epoch": 3, "pop_size": 10}, seed=7)
   labels = model.fit_predict(X, verbose=False)
   print(model.best_parameters, model.best_score_, set(labels))

See :doc:`training` for custom models, repeated experiments and CSV outputs.
