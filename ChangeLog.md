# Version 1.4.0 (unreleased)

### 🔬 Multi-model experiments

- Extended `MetaCluster.execute(clusterers=...)` to compare multiple MEALPY optimizers across all 11 clustering classes. Omit the argument for the original center search.
- Added per-model fit options, paired trial seeds, a `results_` DataFrame and separate CSV summaries and plots for each model. Results distinguish the winning selection score from training or validation reporting metrics.
- All tuners and medoid searches now accept `Data` directly. Manual splits accept validation features and labels. Cross-validation rejects previously scaled splits and never tunes on outer holdouts.

### 🎯 Clustering models

- Added `MhaClusteringTuner` for cloneable scikit-learn clusterers with `fit_predict`. Each MEALPY variable names one estimator parameter. Each candidate gets a separate estimator.
- Added predictive presets for `MhaMiniBatchKMeansTuner` (K, batch size and initialization) and `MhaGaussianMixtureTuner` (component count and covariance type).
- Added `MhaAgglomerativeClusteringTuner` (K and linkage), `MhaSpectralClusteringTuner` (K, RBF gamma and label assignment) and `MhaDBSCANTuner` (radius and minimum samples). Use `fit_predict` or `labels_` for their training partitions.
- Kept the positional KMeans tuning interface and its default SSEI objective. All estimator tuners expose `best_parameters`, `best_estimator`, `best_score_`, `labels_` and `convergence`.
- Added explicit `n_clusters` to center training and experiment execution. It takes precedence over label counts and automatic K selection.

### 🧩 New training methods

- `MhaFeatureSelectionTuner` searches a nonempty binary feature mask jointly with estimator parameters. It scores all partitions in a common feature space and returns a pipeline that applies the learned mask.
- `MhaKMedoidsClustering` selects distinct training exemplars by rank. It supports Manhattan and Euclidean assignments, an unsquared distance objective, alternative internal scores, medoid indices and distance transforms.
- `MhaCVClusteringTuner` reuses shuffled folds across candidates, standardizes each fold from its training rows and refits the winner on all supplied training rows. The default objective is mean validation silhouette.

### 🧪 Validation and reproducibility

- Added `Data.split_train_val_test` and `Data.scale_splits`. Validation and test fractions refer to the full dataset. Optional stratification stays aligned across both splits.
- Corrected `split_train_test(inplace=False)` so it returns arrays without mutating stored splits. Replacing a split clears stale validation data.
- `MetaCluster` and `MhaKCentersClustering` use the training split when present. Predictive tuners accept `X_val` and never fit on those rows. Keep test data for the final evaluation.
- Seeded KMeans, Gaussian mixtures, gap references, MEALPY, fold shuffling and unset estimator random states. Removed global NumPy seeding from tests.
- Trial one uses the root seed. Subsequent trials use distinct consecutive 32-bit seeds shared across optimizers and objectives. Every trial CSV records its seed and trial number.
- Isolated optimizer instances, parameter dictionaries and termination state across runs. Checked sequential, swarm, thread and process execution. Invalid worker settings and unsupported parallel execution now raise explicit errors.
- Corrected elbow selection for nonconsecutive candidates, BIC minimization, negative silhouettes, small datasets and array-valued gap references. Added `bic` and `bayesian_information` while keeping the legacy spelling.

### 📊 Metrics and outputs

- Integrated the PerMetrics 2.2 registry with 23 internal and 27 external scores. Unlabeled search rejects objectives requiring reference labels. Labeled experiments can still optimize external scores explicitly.
- Penalized nonfinite or degenerate partitions in the objective's direction. DBSCAN uses DBCVI by default. Other internal scores exclude noise points.
- Fixed elapsed time reporting, default metric selection, boxplot axis labels, single-epoch curves and comparisons with unequal convergence lengths. Repeated experiments preserve earlier CSVs in separate run directories.
- Replaced Plotly and Kaleido with Matplotlib, already a MEALPY dependency. Export PNG, PDF and SVG without Chrome. HTML now embeds SVG and a data table in place of Plotly zoom and hover.

### 📚 Documentation and citations

- Added migration notes for 1.2.0, 1.3.0 and 1.4.0, runnable README examples and a downloadable HTML documentation artifact for each successful CI build.
- Distinguished the Zenodo concept DOI for the software from the SoftwareX paper DOI. Updated the citation file to Citation File Format 1.2.0.

### 📦 Compatibility and maintenance

- Raised the Python minimum to 3.8, MEALPY to 3.1.0, PerMetrics to 2.2.0 and scikit-learn to 1.3.2. Removed the NumPy 1.26 cap and aligned visualization dependencies.
- Added an isolated build configuration, included requirements in the source distribution and verified bundled data loading from the wheel.
- Replaced obsolete dependency downloads in GitHub Actions with package installs and pip caching. Test Python 3.8–3.14 on pushes to master and development branches, pull requests and releases. Publication is restricted to published releases after tests and packaging succeed.
- Added executable examples, regression tests, Ruff checks, a strict Sphinx build and API documentation for the new classes. Corrected installation links, package badges, DOI targets and the MEALPY optimizer name in the quick start.

---------------------------------------------------------------------


# Version 1.3.0

### General Updates
- Updated GitHub Actions workflows.
- Updated `mealpy` dependency to the latest release (v3.0.3).
- Updated documentation and examples.
- Updated `ChangeLog.md`, `CITATION.cff`, and `README.md`.

### Bug Fixes
- Fixed warning issue in `KMeans` class.
- Fixed bugs in:
  - `MhaKMeansTuner` class (compatibility with latest `mealpy`).
  - `MhaKCentersClustering` class (compatibility with latest `mealpy`).
  - `MetaCluster` class (compatibility with latest `mealpy`).

---------------------------------------------------------------------

# Version 1.2.0

+ Add class `MhaKMeansTuner` that can tune hyper-parameters of KMeans model using Metaheuristic Algorithms (MHAs)
+ Add class `MhaKCentersClustering` that can optimize the center weights of KMeans model using MHAs
+ Update required version of mealpy to 3.0.1
+ Update documents, examples, ChangeLog.md, CITATION.cff, README.md

---------------------------------------------------------------------

# Version 1.1.0

+ Update required version of PERMETRICS to 1.5.0
+ **Speed up 10x-100x** for the computation time of objective functions.
+ Update all cluster_finder methods.
+ Add customization functions to save figures. 
+ Update documents, examples, ChangeLog.md, CITATION.cff, README.md

---------------------------------------------------------------------

# Version 1.0.2

+ Update ChangeLog.md, CITATION.cff, MANIFEST.in, README.md
+ Add document website
+ Fix bug in dataset

---------------------------------------------------------------------

# Version 1.0.1

+ Add ChangeLog.md 
+ Update citation
+ Add logo
+ Update requirements libraries

---------------------------------------------------------------------

# Version 1.0.0 (First version)
+ Add project's information (MANIFEST.in, LICENSE, README.md, requirements.txt, CITATION.cff, CODE_OF_CONDUCT.md)
+ Add supported data folder
+ Add utils module
+ Add examples and tests folder
+ Add MetaCluster class
+ Add Github's Action

