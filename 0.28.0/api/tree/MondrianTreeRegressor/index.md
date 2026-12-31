# MondrianTreeRegressor

Mondrian Tree Regressor.

By default, this implementation assumes that all feature values are scaled between 0 and 1. If you cannot assume the minimum and maximum values for each feature, you can use [preprocessing.MinMaxScaler](<https://riverml.xyz/0.28.0/api/preprocessing/MinMaxScaler>) as an initial preprocessing step. This is important because Mondrian trees are highly sensitive to feature scaling, as the distance between a sample and the node's bounding box is calculated as the sum of the distances across all features.

## Parameters

- **step**

  *Type* → `float`

  *Default* → `1.0`

  Step of the tree.
- **use\_aggregation**

  *Type* → `bool`

  *Default* → `True`

  Whether to use aggregation weighting techniques or not.
- **iteration**

  *Type* → `int`

  *Default* → `0`

  Number iterations to do during training.
- **max\_nodes**

  *Type* → `int | None`

  *Default* → `None`

  Maximum number of nodes allowed in the tree. No new splits will occur once this limit is reached. If `None`, the tree grows without bound.
- **seed**

  *Type* → `int | None`

  *Default* → `None`

  Random seed for reproducibility.

## Methods

> [!NOTE]
>
> **learn\_one**
>
> Fits to a set of features `x` and a real-valued target `y`.
>
> **Parameters**
>
> - **x** — `Features`
> - **y** — `float`

> [!NOTE]
>
> **predict\_one**
>
> Predict the label of the samples.
>
> **Parameters**
>
> - **x** — `Features`

## Notes

The Mondrian Tree Regressor is a type of decision tree that bases splitting decisions over a Mondrian process.

## References

- [Lakshminarayanan, B., Roy, D.M. and Teh, Y.W., 2014. Mondrian forests: Efficient online random forests. Advances in neural information processing systems, 27. (pages 2-4)](<https://proceedings.neurips.cc/paper_files/paper/2014/hash/195c9c0797f42473f2c2f922c4cf52cf-Abstract.html>)
