# convert\_sklearn\_to\_river

Wrap a scikit-learn estimator to make it compatible with river.

## Parameters

- **estimator**

  *Type* → `_IncrementalEstimator`
- **classes**

  *Type* → `list[base.typing.ClfTarget] | None`

  *Default* → `None`

  Class names. Required for classifiers, and not accepted for regressors.
