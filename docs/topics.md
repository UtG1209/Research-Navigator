# Topics and frozen split

Source: the 25 ML topics of ARC-Bench, `vendor/AutoResearchClaw/experiments/arc_bench/config/ml/` (`topics.yaml` registry and `manifests/ML01-ML25.yaml`), copied verbatim to `scripts/topics_raw/`. Hugging Face was not needed: the ARC repo lists all 25.

The area name of a topic is the manifest `title` field, unedited. Nothing else from the manifests (topic sentence, synthesis, conditions, metrics, datasets, rubrics) is stored under `navigator/`; the agent receives only the area name (`navigator.topics.loader.topic_area`), because the detailed questions were written after the cutoff T.

Split: seed 20261122, 10 dev / 10 test / 5 dry, built once by `scripts/build_topics.py` (refuses to overwrite) and locked by the sha256 in `navigator/topics/split.lock` (`assert_split_frozen`). Stratification: topics are grouped by hand into 5 ML subareas (below); each group is shuffled with the seed, the groups are concatenated and dealt in the repeating order dev, test, dev, test, dry, so every group is spread over dev and test. Group sizes are 4 to 7, so dry gets only some groups.

| id | area | group | split | source |
|---|---|---|---|---|
| ML01 | Dropout regularization strategies on shallow tabular MLPs | supervised-tabular | dev | scripts/topics_raw/ML01.yaml (title) |
| ML02 | Bagging vs boosting vs stacking for noisy non-linear regression | supervised-tabular | test | scripts/topics_raw/ML02.yaml (title) |
| ML03 | CPU comparison of Nelder-Mead, Powell, and CMA-ES on non-convex functions | optimization-and-tuning | dry | scripts/topics_raw/ML03.yaml (title) |
| ML04 | Effect of standard, min-max, and robust scaling on KNN classification | supervised-tabular | dev | scripts/topics_raw/ML04.yaml (title) |
| ML05 | Dimensionality reduction methods for preserving cluster structure in synthetic high-dimensional data | unsupervised-structure | test | scripts/topics_raw/ML05.yaml (title) |
| ML06 | Adaptive learning-rate schedules for logistic-regression convergence on binary classification | optimization-and-tuning | dev | scripts/topics_raw/ML06.yaml (title) |
| ML07 | Text feature extraction trade-offs: TF-IDF vs count vs hashing with NB/SVM | other-learning-settings | test | scripts/topics_raw/ML07.yaml (title) |
| ML08 | Impact of imbalance-handling strategies on sklearn binary classifiers | supervised-tabular | test | scripts/topics_raw/ML08.yaml (title) |
| ML09 | Bayesian optimization vs grid vs random search for random-forest tuning | optimization-and-tuning | test | scripts/topics_raw/ML09.yaml (title) |
| ML10 | Cross-validation strategy reliability for small-sample model selection | optimization-and-tuning | test | scripts/topics_raw/ML10.yaml (title) |
| ML11 | Benchmarking classical unsupervised outlier detectors under controlled anomaly injection | unsupervised-structure | test | scripts/topics_raw/ML11.yaml (title) |
| ML12 | Comparing clustering algorithms on synthetic non-convex and anisotropic shapes | unsupervised-structure | dev | scripts/topics_raw/ML12.yaml (title) |
| ML13 | Evaluating kernel choices for Gaussian Process regression on synthetic 1-D and 5-D functions | other-learning-settings | dry | scripts/topics_raw/ML13.yaml (title) |
| ML14 | Comparing split-conformal, Mondrian conformal, and CQR-style intervals on heteroscedastic regression | other-learning-settings | dev | scripts/topics_raw/ML14.yaml (title) |
| ML15 | Filter-based vs embedded L1 feature selection with injected noise features | supervised-tabular | dev | scripts/topics_raw/ML15.yaml (title) |
| ML16 | Bandit algorithm robustness under stationary and drifting reward regimes | sequential-online-dynamics | dry | scripts/topics_raw/ML16.yaml (title) |
| ML17 | Topic-model comparison on small 20newsgroups subsets: LDA vs NMF vs LSA | unsupervised-structure | dev | scripts/topics_raw/ML17.yaml (title) |
| ML18 | Post-hoc calibration methods for sklearn classifiers on tabular benchmarks | supervised-tabular | dry | scripts/topics_raw/ML18.yaml (title) |
| ML19 | Comparing graph- and pseudo-label-based semi-supervised learning on small tabular datasets | other-learning-settings | dry | scripts/topics_raw/ML19.yaml (title) |
| ML20 | Classical forecaster robustness on synthetic seasonal time series | sequential-online-dynamics | dev | scripts/topics_raw/ML20.yaml (title) |
| ML21 | PC vs GES vs NOTEARS-linear for recovering small Gaussian linear-SEM DAGs | other-learning-settings | test | scripts/topics_raw/ML21.yaml (title) |
| ML22 | Active learning query strategies for logistic regression on small tabular pools | other-learning-settings | test | scripts/topics_raw/ML22.yaml (title) |
| ML23 | Pointwise vs pairwise vs listwise learning-to-rank on synthetic query-document benchmarks | other-learning-settings | dev | scripts/topics_raw/ML23.yaml (title) |
| ML24 | Online binary classification under concept drift: SGD, PA, NB, and FTRL | sequential-online-dynamics | test | scripts/topics_raw/ML24.yaml (title) |
| ML25 | Reservoir computing vs MLP vs GP for short-horizon Lorenz-63 forecasting | sequential-online-dynamics | dev | scripts/topics_raw/ML25.yaml (title) |
