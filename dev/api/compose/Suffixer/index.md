# Suffixer

Appends a suffix on features names.

## Parameters

- **suffix**

  *Type* → `str`

## Examples

```python
from river import compose

x = {'a': 42, 'b': 12}
compose.Suffixer('_suffix').transform_one(x)
```

```text
{'a_suffix': 42, 'b_suffix': 12}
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
