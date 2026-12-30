# Unreleased

## Breaking changes

- Removed the combined mini-batch and supervised transformer base classes. Protocols under `base.typing` now describe these capabilities.
- Added `base.unwrap_estimator` to access the terminal estimator in a nested composite estimator.
- `metrics.ROCAUC()` now calculates exact ROC AUC and uses memory proportional to the number of distinct scores. Set `decimals` to round scores. The deprecated `n_thresholds` parameter still selects the fixed-threshold approximation.
- Replace `metrics.RollingROCAUC` with `utils.Rolling(metrics.ROCAUC, window_size=...)`. Tied positive and negative scores now receive half credit. Rebuild windows pickled with the removed class.
- Active-learning classifiers now use the standard return types for `predict_one` and `predict_proba_one`. Use `query_one` for `(label, ask_for_label)` or `query_proba_one` for `(probabilities, ask_for_label)`. If the flag is true, obtain the label and call `learn_one(x, y)`.
- `metrics.Silhouette` now requires a clusterer that exposes `centers`. Progressive validation raises a compatibility error for clusterers without centroid access.

## Dependencies

- Polars support now requires version 2. Install it with `pip install "river[polars]"`.

## bandit

- `EpsilonGreedy` and `UCB` now favour the arms with the lowest error when the reward is a metric such as `metrics.MAE`.

## compose

- Strict typing for `compose`.
- Pipelines now build their execution plans during construction. One-observation learning and prediction performance is unchanged or faster.
- Fixed `Select.transform_many` to preserve rows and the pandas index when selecting zero columns.

## ensemble

- Strict typing for `ensemble`. Type checking distinguishes classifier members from regressor members.
- `VotingClassifier`, `StackingClassifier`, and `EWARegressor` accept any iterable of models, including generators.
- Fixed the `me` and `half` resampling options in `LeveragingBaggingClassifier`.
- `SRPRegressor` now applies `drift_detection_criteria` to its members, including background members and members loaded from older pickles. The default criterion tracks absolute prediction error.
- `VotingClassifier.predict_proba_one` returns normalized member probabilities in soft voting mode. Probability calls in hard voting mode raise `NotImplementedError`.
- Fixed integer subspace sizes of two and negative integer subspace sizes in Streaming Random Patches.

## evaluate

- `progressive_val_score` and `iter_progressive_val_score` respect the window when you pass a metric wrapped in `utils.Rolling`. Type checkers verify the dataset target for target-based metrics.
- Progressive validation honors label requests from active classifiers at the end of pipelines and reports how many labels the model uses. Active classifiers forward supported learning arguments, such as sample weights, to the wrapped classifier.
- Delayed and rolling clustering evaluation use the features and centroids from each prediction. Rolling clustering keeps those values until the observation leaves the window.

## forest

- `OXTRegressor` now honors integer `max_features`, accepts single-feature input with `max_features="random"`, and preserves `resampling_rate` when resampling is disabled.

## linear_model

- Fixed `BayesianLinearRegression` to use `alpha` as the prior precision, retain the prior during smoothing, and keep online and mini-batch learning finite and consistent with absent or collinear features.

## metrics

- Strict typing for `metrics`. Clustering and target-based metrics share score retrieval and comparison through `metrics.base.BaseMetric`.
- `Silhouette` now uses the second-nearest centroid when calculating the score. Scores can change for clusterers with two or more than three centroids.
- `Metrics.clone(include_attributes=True)` preserves the state of its member metrics. `RollingPRAUC` accepts unit sample weights and raises an error for other weights.

## model_selection

- Strict typing for `model_selection`. Selectors validate candidates from one-shot iterators, and classifier selectors forward prediction keyword arguments to the selected model.
- `BanditRegressor` now picks the best model instead of the worst when lower is better for the metric, as with `metrics.MAE` ([#2166](https://github.com/online-ml/river/issues/2166)).

## preprocessing

- Strict typing for `preprocessing`. Encoders and projections expose their output key and value types.
- Fixed `LDA.learn_one` on empty documents when `alpha_beta` is an integer.
- Added `preprocessing.SVD`, an incremental singular value decomposition with an optional rolling window.
- `SVD` uses dense initialization for small matrices when the selected solver is LOBPCG.
- Fixed negative or inaccurate batch variances in `StandardScaler.learn_many` for features with large offsets ([#2102](https://github.com/online-ml/river/issues/2102)).

## stats

- Fixed `Cov.revert` near the degrees-of-freedom boundary, including rolling covariance with fractional weights. `Cov` and `Var` now store normalized estimates to avoid overflow from growing sums.
- Fixed `Mean` when merging very large weights and when removing observations with fractional weights.
- Improved the supported numerical range of `PearsonCorr`, `Skew`, and `Kurtosis`.
- Sped up copies of running statistics in regression trees, drift detectors, and grouped feature aggregations.

## tree

- Fixed naive Bayes prediction during error tracking in `LASTClassifier` and zero division during poor-attribute pruning in Hoeffding tree regressors.
- The Rust-backed `tree.HoeffdingTreeClassifier`, along with ensembles such as `forest.ARFClassifier`, no longer leaves its leaves permanently switched off when one class dominates. Leaves continue learning and can split again when appropriate, restoring the behaviour of version 0.26.1.
- `tree.HoeffdingTreeClassifier` and `forest.ARFClassifier` no longer crash on string feature values. Models whose first sample has non-numeric values use the Python implementation, which handles them as nominal features, as in version 0.26.1.

## utils

- A min-heap eliminates window copies in `utils.TimeRolling`. In local benchmarks with a 4,096-observation window, updates were 29× faster for ordered input and 12× faster for out-of-order input. Rebuild windows pickled with older versions.
- Type checkers now prevent reassignment of the wrapped `obj` in `utils.Rolling` and `utils.TimeRolling`.
