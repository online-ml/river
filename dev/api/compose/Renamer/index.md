# Renamer

Renames features following substitution rules.

## Parameters

- **mapping**

  *Type* → `dict[str, str]`

  Dictionary describing substitution rules. Keys in `mapping` that are not a feature's name are silently ignored.

## Examples

```python
from river import compose

mapping = {'a': 'v', 'c': 'o'}
x = {'a': 42, 'b': 12}
compose.Renamer(mapping).transform_one(x)
```

```text
{'b': 12, 'v': 42}
```

## Methods

> [!NOTE]
>
> **transform\_one**
>
> Transform a set of features `x`.
>
> **Parameters**
>
> - **x** — `dict[base.typing.FeatureName, typing.Any]`
>
> **Returns**
>
> `dict&#91;base.typing.FeatureName, typing.Any&#93;`: The transformed values.
