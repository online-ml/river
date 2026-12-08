# Unreleased

## Breaking changes

- Removed the combined mini-batch and supervised transformer base classes. Protocols under `base.typing` now describe these capabilities.
- Added `base.unwrap_estimator` to access the terminal estimator in a nested composite estimator.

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

- Added `utils.CalibratedClassifier`, a wrapper that recalibrates a binary classifier's probability estimates with online Platt scaling. It fits a logistic function $\sigma(a \cdot s + b)$ on the wrapped model's score, where the score is read out-of-sample (before the wrapped model learns on the current sample), and updates its slope $a$ and intercept $b$ with a gradient step on the log-loss at every `learn_one`. It starts from the identity mapping ($a=1$, $b=0$), so it is a no-op until data flows in.
