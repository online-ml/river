# Unreleased

## Breaking changes

- Removed the combined mini-batch and supervised transformer base classes. Protocols under `base.typing` now describe these capabilities.
- Added `base.unwrap_estimator` to access the terminal estimator in a nested composite estimator.
- Previously pickled `utils.TimeRolling` windows must be rebuilt.

## Dependencies

- Polars support now requires version 2. Install it with `pip install "river[polars]"`.

## compose

- Strict typing for `compose`.
- Pipelines now build their execution plans during construction. One-observation learning and prediction performance is unchanged or faster.
- Fixed `Select.transform_many` to preserve rows and the pandas index when selecting zero columns.

## linear_model

- Fixed `BayesianLinearRegression` to use `alpha` as the prior precision, retain the prior during smoothing, and keep online and mini-batch learning finite and consistent with absent or collinear features.

## preprocessing

- Fixed negative or inaccurate batch variances in `StandardScaler.learn_many` for features with large offsets ([#2102](https://github.com/online-ml/river/issues/2102)).

## stats

- Fixed `Cov.revert` near the degrees-of-freedom boundary, including rolling covariance with fractional weights. `Cov` and `Var` now store normalized estimates to avoid overflow from growing sums.
- Fixed `Mean` when merging very large weights and when removing observations with fractional weights.
- Improved the supported numerical range of `PearsonCorr`, `Skew`, and `Kurtosis`.
- Sped up copies of running statistics in regression trees, drift detectors, and grouped feature aggregations.

## tree

- The Rust-backed `tree.HoeffdingTreeClassifier`, along with ensembles such as `forest.ARFClassifier`, no longer leaves its leaves permanently switched off when one class dominates. Leaves continue learning and can split again when appropriate, restoring the behaviour of version 0.26.1.

## utils

- Sped up `utils.TimeRolling` by using a min-heap to remove expired observations. The previous implementation copied the remaining window whenever any observations expired. In local benchmarks with a window of about 4,096 observations, updates were 29× faster on ordered streams and 12× faster on out-of-order streams.
