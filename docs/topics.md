# Topics and frozen split

Source: the 25 ML topics of ARC-Bench, `vendor/AutoResearchClaw/experiments/arc_bench/config/ml/` (`topics.yaml` registry and `manifests/ML01-ML25.yaml`), copied verbatim to `scripts/topics_raw/`. Hugging Face was not needed: the ARC repo lists all 25.

The area name of a topic is a short generic subject area (3 to 8 words) written by hand from the manifest `title` (source: scripts/topics_raw/MLnn.yaml, `title` field): the method lists, the comparison and the evaluation setup are dropped (controller ruling, D41). topics.json is frozen by `topics.lock` (`assert_topics_frozen`). Nothing else from the manifests (topic sentence, synthesis, conditions, metrics, datasets, rubrics) is stored under `navigator/`; the agent receives only the area name (`navigator.topics.loader.topic_area`), because the detailed questions were written after the cutoff T.

Split: seed 20261122, 10 dev / 10 test / 5 dry, built once by `scripts/build_topics.py` (refuses to overwrite) and locked by the sha256 in `navigator/topics/split.lock` (`assert_split_frozen`). Stratification: topics are grouped by hand into 5 ML subareas (below); each group is shuffled with the seed, the groups are concatenated and dealt in the repeating order dev, test, dev, test, dry, so every group is spread over dev and test. Group sizes are 4 to 7, so dry gets only some groups.

Post-hoc adjustment (D42, recorded under `adjustments` in split.json): ML12 and ML21 were swapped, so ML12 (clustering) sits in test with ML05 (dimensionality reduction for clustering). Counts stay 10/10/5, dry unchanged. The table shows the final split.

| id | old title (manifest) | area (agent sees this) | group | split |
|---|---|---|---|---|
| ML01 | Dropout regularization strategies on shallow tabular MLPs | Dropout regularization for neural networks | supervised-tabular | dev |
| ML02 | Bagging vs boosting vs stacking for noisy non-linear regression | Ensemble methods for regression | supervised-tabular | test |
| ML03 | CPU comparison of Nelder-Mead, Powell, and CMA-ES on non-convex functions | Gradient-free numerical optimization | optimization-and-tuning | dry |
| ML04 | Effect of standard, min-max, and robust scaling on KNN classification | Feature scaling for nearest-neighbour classification | supervised-tabular | dev |
| ML05 | Dimensionality reduction methods for preserving cluster structure in synthetic high-dimensional data | Dimensionality reduction for clustering | unsupervised-structure | test |
| ML06 | Adaptive learning-rate schedules for logistic-regression convergence on binary classification | Learning-rate schedules for logistic regression | optimization-and-tuning | dev |
| ML07 | Text feature extraction trade-offs: TF-IDF vs count vs hashing with NB/SVM | Text feature extraction for classification | other-learning-settings | test |
| ML08 | Impact of imbalance-handling strategies on sklearn binary classifiers | Class imbalance in classification | supervised-tabular | test |
| ML09 | Bayesian optimization vs grid vs random search for random-forest tuning | Hyperparameter optimization for random forests | optimization-and-tuning | test |
| ML10 | Cross-validation strategy reliability for small-sample model selection | Cross-validation for small-sample model selection | optimization-and-tuning | test |
| ML11 | Benchmarking classical unsupervised outlier detectors under controlled anomaly injection | Unsupervised outlier detection | unsupervised-structure | test |
| ML12 | Comparing clustering algorithms on synthetic non-convex and anisotropic shapes | Unsupervised clustering algorithms | unsupervised-structure | test |
| ML13 | Evaluating kernel choices for Gaussian Process regression on synthetic 1-D and 5-D functions | Kernel selection for Gaussian process regression | other-learning-settings | dry |
| ML14 | Comparing split-conformal, Mondrian conformal, and CQR-style intervals on heteroscedastic regression | Conformal prediction intervals for regression | other-learning-settings | dev |
| ML15 | Filter-based vs embedded L1 feature selection with injected noise features | Feature selection for classification | supervised-tabular | dev |
| ML16 | Bandit algorithm robustness under stationary and drifting reward regimes | Multi-armed bandit algorithms | sequential-online-dynamics | dry |
| ML17 | Topic-model comparison on small 20newsgroups subsets: LDA vs NMF vs LSA | Topic modelling for text corpora | unsupervised-structure | dev |
| ML18 | Post-hoc calibration methods for sklearn classifiers on tabular benchmarks | Probability calibration for classifiers | supervised-tabular | dry |
| ML19 | Comparing graph- and pseudo-label-based semi-supervised learning on small tabular datasets | Semi-supervised learning on tabular data | other-learning-settings | dry |
| ML20 | Classical forecaster robustness on synthetic seasonal time series | Classical time series forecasting | sequential-online-dynamics | dev |
| ML21 | PC vs GES vs NOTEARS-linear for recovering small Gaussian linear-SEM DAGs | Causal structure learning from data | other-learning-settings | dev |
| ML22 | Active learning query strategies for logistic regression on small tabular pools | Active learning for classification | other-learning-settings | test |
| ML23 | Pointwise vs pairwise vs listwise learning-to-rank on synthetic query-document benchmarks | Learning to rank for retrieval | other-learning-settings | dev |
| ML24 | Online binary classification under concept drift: SGD, PA, NB, and FTRL | Online learning under concept drift | sequential-online-dynamics | test |
| ML25 | Reservoir computing vs MLP vs GP for short-horizon Lorenz-63 forecasting | Reservoir computing for chaotic time series | sequential-online-dynamics | dev |
