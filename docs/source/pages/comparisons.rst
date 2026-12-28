🔬 Comparing optimizers and clusterers
======================================

``MetaCluster.execute`` runs each optimizer against each clustering model,
objective and trial. Omitting ``clusterers`` keeps the original center search.
Use ``MetaCluster.get_support("clusterer")`` to see the registered class names.

A shared validation split
-------------------------

The following comparison runs 12 searches. All three tuners fit training rows
and use the same validation rows. The reporting metrics also use validation
rows because the example sets ``evaluation="validation"``. Each optimizer gets
the same two trial seeds. Only the search spaces differ by clusterer.

.. literalinclude:: ../../../examples/exam_compare_clusterers.py
   :language: python

Search configuration
--------------------

* Pass one class, class name, configured instance or a list of these to use
  default fit settings. Use a dictionary to supply options for each class.
  Each class may appear once per call.
* Pass ``max_clusters`` or ``mealpy_bound`` to tuners. For a custom estimator,
  configure an instance of ``MhaClusteringTuner`` and supply named bounds.
  Center searches accept ``n_clusters`` or ``cluster_finder``. Medoid searches
  accept ``n_clusters`` and ``metric``.
* The experiment supplies the optimizer, its parameters and trial seed.
  Configured templates retain their estimator and fold options and stay
  unfitted. Trial seeds increment from the root seed modulo 2**32.
* Set ``list_obj=["SI"]`` for a common objective across models. Omit
  ``list_obj`` to use each model's default. Medoid inertia is specific to
  medoids. Only center comparisons accept external objectives and require
  training labels for them. External reporting metrics require labels on
  the reported split.
* Use ``evaluation="train"`` (the default) for transductive models. DBSCAN,
  spectral and agglomerative clustering do not predict unseen rows.
  Mixed comparisons can report on training rows. Compare like selection
  protocols when ranking optimizers.

Cross-validation
----------------

Use raw training data and a configured CV tuner to compare optimizers on
identical inner folds for each trial. The CV objective and the score of a
refitted model on training rows answer different questions. Select by
``best_score`` for CV. The experiment leaves test rows untouched.

.. literalinclude:: ../../../examples/exam_compare_cv.py
   :language: python

Reading the results
-------------------

``results_`` is a pandas DataFrame with the same rows as
``result_metrics.csv``. Use ``clusterer``, ``optimizer``, ``obj`` and ``trial``
to join the metrics, labels and convergence files. The mean and standard
deviation files aggregate trials separately for each model, optimizer and
objective. Plots include the class name in multi-model runs.

.. list-table::
   :header-rows: 1

   * - Column
     - Meaning
   * - selection
     - Training rows, validation rows or inner CV folds used to choose the winner.
   * - best_score
     - Winning objective on the selection data. Follow the metric's min/max direction.
   * - evaluation
     - Rows used for the requested reporting metrics and saved labels.
   * - n_clusters
     - Distinct non-noise groups in the fitted training labels.
   * - n_noise
     - Number of noise assignments on the reporting split.
   * - best_parameters
     - JSON of tuned parameters, medoid indices or center count.
   * - time_run
     - Elapsed seconds for training and refitting, excluding report generation.

External scores include all reported rows. Internal scores exclude noise
except DBCVI. An undefined internal score on a degenerate reporting split
is recorded as a missing value.
