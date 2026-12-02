# PreviousImputer

Imputes missing values by using the most recent value.

## Examples

```python
from river import preprocessing

imputer = preprocessing.PreviousImputer()

imputer.learn_one({'x': 1, 'y': 2})
imputer.transform_one({'y': None})
```

```text
{'y': 2}
```

```python
imputer.transform_one({'x': None})
```

```text
{'x': 1}
```

## Methods

> [!NOTE]
>
> **learn\_one**

> [!NOTE]
>
> **transform\_one**
>
> Transform a set of features `x`.
>
> **Parameters**
>
> - **x** — `dict[base.typing.FeatureName, Any]`
>
> **Returns**
>
> `dict&#91;base.typing.FeatureName, Any&#93;`: The transformed values.
