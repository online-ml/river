# SVD

Online Singular Value Decomposition (SVD).

## Parameters

- **n\_components**

  *Type* → `int`

  *Default* → `2`

  Desired dimensionality of output data. The default value is useful for visualisation.
- **warmup\_size**

  *Type* → `int`

  *Default* → `0`

  Number of initial samples to use for the initialization of the algorithm.
- **force\_orth**

  *Type* → `bool`

  *Default* → `True`

  If True, the algorithm will force the singular vectors to be orthogonal. *Note*: Significantly increases the computational cost.
- **solver\_name**

  *Type* → `str`

  *Default* → `arpack`

  Solver passed to `scipy.sparse.linalg.svds` for the initial decomposition when `n_components` is smaller than the data. Later updates use a dense SVD.
- **seed**

  *Type* → `int | None`

  *Default* → `None`

  Random seed.
- **track\_u**

  *Type* → `bool`

  *Default* → `False`

  Whether to expose the left singular vectors in `U`.
- **window\_size**

  *Type* → `int | None`

  *Default* → `None`

  Number of observations in the rolling window. If `None`, the window grows with the stream. Set `warmup_size` at or below `window_size` to fit within the window.

## Attributes

- **feature\_names\_in\_**

  List of input features.
- **U**

  Left singular vectors (n\_seen, rank), or `None` if `track_u=False`.
- **s**

  Singular values (rank,).
- **V**

  Right singular vectors (n\_features\_in\_, rank).

## Examples

```python
import numpy as np
import pandas as pd
from river import preprocessing

np.random.seed(0)
r = 3
m = 4
n = 80
X = pd.DataFrame(np.linalg.qr(np.random.rand(n, m))[0])
svd = preprocessing.SVD(n_components=r, force_orth=False, track_u=True)
svd.learn_many(X.iloc[: r * 2])
svd.U.shape == (r * 2, r), svd.V.shape == (m, r)
```

```text
(True, True)
```

```python
svd.transform_one(X.iloc[10].to_dict())
```

```text
{0: ...0.0494..., 1: ...0.0030..., 2: ...0.0111...}
```

```python
for _, x in X.iloc[10:-1].iterrows():
    svd.learn_one(x.to_dict())
svd.transform_one(X.iloc[0].to_dict())
```

```text
{0: ...0.0488..., 1: ...0.0613..., 2: ...0.1150...}
```

```python
svd.learn_one(X.iloc[-1].to_dict())
svd.transform_one(X.iloc[0].to_dict())
```

```text
{0: ...0.0409..., 1: ...0.0336..., 2: ...0.1287...}
```

```python
rolling = preprocessing.SVD(window_size=3)
rolling.learn_many(X.iloc[:6])
rolling.n_seen
```

```text
3
```

```python
svd = preprocessing.SVD(n_components=0, warmup_size=3, force_orth=True)
svd.U is None
```

```text
True
```

```python
svd.learn_many(X.iloc[:30])

svd.learn_many(X.iloc[30:60])
svd.transform_many(X.iloc[60:62]).abs()
```

```text
           0         1         2         3
60  0.103403   0.134656  0.108399  0.125872
61  0.063485   0.023943  0.120235  0.088502
```

## Methods

> [!NOTE]
>
> **learn\_many**
>
> Learn many samples from the data.
>
> **Parameters**
>
> - **X** — `IntoDataFrame`

> [!NOTE]
>
> **learn\_one**
>
> Learn from one observation.
>
> **Parameters**
>
> - **x** — `dict[base.typing.FeatureName, Any]`

> [!NOTE]
>
> **transform\_many**
>
> Transform many samples from the data.
>
> **Parameters**
>
> - **X** — `IntoDataFrameT`
>
> **Returns**
>
> `IntoDataFrameT`: The transformed samples.

> [!NOTE]
>
> **transform\_one**
>
> Transform one sample from the data.
>
> **Parameters**
>
> - **x** — `dict[base.typing.FeatureName, Any]`
>
> **Returns**
>
> `dict&#91;base.typing.FeatureName, Any&#93;`: The transformed sample.

## References

- Brand, M. (2006). Fast low-rank modifications of the thin singular value decomposition. Linear Algebra and its Applications, 415(1), pp.20-30. doi:[10.1016/j.laa.2005.07.021](<https://doi.org/10.1016/j.laa.2005.07.021>).
