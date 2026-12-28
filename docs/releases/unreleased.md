# Unreleased

## Breaking changes

- Removed the combined mini-batch and supervised transformer base classes. Protocols under `base.typing` now describe these capabilities.
- Added `base.unwrap_estimator` to access the terminal estimator in a nested composite estimator.
- `metrics.ROCAUC()` now calculates exact ROC AUC and uses memory proportional to the number of distinct scores. Set `decimals` to round scores. The deprecated `n_thresholds` parameter still selects the fixed-threshold approximation.
- Replace `metrics.RollingROCAUC` with `utils.Rolling(metrics.ROCAUC, window_size=...)`. Tied positive and negative scores now receive half credit. Rebuild windows pickled with the removed class.

## Dependencies

- Polars support now requires version 2. Install it with `pip install "river[polars]"`.

## compose

- Strict typing for `compose`.
- Pipelines now build their execution plans during construction. One-observation learning and prediction performance is unchanged or faster.
- Fixed `Select.transform_many` to preserve rows and the pandas index when selecting zero columns.

## evaluate

- `progressive_val_score` and `iter_progressive_val_score` now respect the window when you pass a metric wrapped in `utils.Rolling`.

## linear_model

- Fixed `BayesianLinearRegression` to use `alpha` as the prior precision, retain the prior during smoothing, and keep online and mini-batch learning finite and consistent with absent or collinear features.

## preprocessing

- Added `preprocessing.SVD`, an incremental singular value decomposition with an optional rolling window.
- Fixed negative or inaccurate batch variances in `StandardScaler.learn_many` for features with large offsets ([#2102](https://github.com/online-ml/river/issues/2102)).

## stats

- Fixed `Cov.revert` near the degrees-of-freedom boundary, including rolling covariance with fractional weights. `Cov` and `Var` now store normalized estimates to avoid overflow from growing sums.
- Fixed `Mean` when merging very large weights and when removing observations with fractional weights.
- Improved the supported numerical range of `PearsonCorr`, `Skew`, and `Kurtosis`.
- Sped up copies of running statistics in regression trees, drift detectors, and grouped feature aggregations.

## tree

- The Rust-backed `tree.HoeffdingTreeClassifier`, along with ensembles such as `forest.ARFClassifier`, no longer leaves its leaves permanently switched off when one class dominates. Leaves continue learning and can split again when appropriate, restoring the behaviour of version 0.26.1.

## utils

- A min-heap eliminates window copies in `utils.TimeRolling`. In local benchmarks with a 4,096-observation window, updates were 29× faster for ordered input and 12× faster for out-of-order input. Rebuild windows pickled with older versions.
