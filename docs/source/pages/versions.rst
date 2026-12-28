📦 Version and migration guide
==============================

These notes cover the releases after 1.1. Use the package version printed
by the following command to select the matching instructions.

.. code-block:: bash

   python -c "import metacluster; print(metacluster.__version__)"

1.4.0 development branch
------------------------

Install the development version using :doc:`quick_start`. The current branch
supports Python 3.8 and newer, MEALPY 3.1 or newer, and PerMetrics 2.2 or
newer. The API reference is generated from the installed source at build time.

* Existing center comparisons continue to work with ``execute(data)``.
  Add ``clusterers`` to compare optimizers on a new model or several models.
  See :doc:`comparisons`.
* A split ``Data`` now trains on its training rows. Use a fresh unsplit
  object to analyze all rows. Use raw training data for CV. See :doc:`training`.
* The experiment CSVs now include clusterer, seed, selection method and
  reporting split. Update joins and filters to include the model name.
  The first trial retains the root seed and each later trial increments it.
* Static plots use Matplotlib. The HTML export contains SVG and an expandable
  table. Plotly, Kaleido and Chrome are no longer required.

Each successful GitHub Actions build provides a ``documentation-html``
artifact. Download and unpack it, then open ``index.html`` to read the exact
documentation for that commit.

1.3.0
-----

The `1.3.0 source and examples <https://github.com/thieu1995/MetaCluster/tree/v1.3.0>`_
updated MEALPY compatibility across the three original models. Use the
``OriginalFBIO`` optimizer name when upgrading older experiments to MEALPY 3.1.
Retain the original environment if you need to reproduce a published run.

1.2.0
-----

The `1.2.0 source and examples <https://github.com/thieu1995/MetaCluster/tree/v1.2.0>`_
introduced ``MhaKMeansTuner`` and ``MhaKCentersClustering``. The former
tunes scikit-learn parameters and the latter optimizes center coordinates.
Both remain available from the package root in 1.4.0.
