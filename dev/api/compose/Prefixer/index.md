# Prefixer

Prepends a prefix on features names.

## Parameters

- **prefix**

  *Type* → `str`

## Examples

```python
from river import compose

x = {'a': 42, 'b': 12}
compose.Prefixer('prefix_').transform_one(x)
```

```text
{'prefix_a': 42, 'prefix_b': 12}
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
