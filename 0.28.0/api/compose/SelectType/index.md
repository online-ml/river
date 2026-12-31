# SelectType

Selects features based on their type.

This is practical when you want to apply different preprocessing steps to different kinds of features. For instance, a common usecase is to apply a [`preprocessing.StandardScaler`](<https://riverml.xyz/0.28.0/api/preprocessing/StandardScaler>) to numeric features and a [`preprocessing.OneHotEncoder`](<https://riverml.xyz/0.28.0/api/preprocessing/OneHotEncoder>) to categorical features.

## Examples

```python
import numbers
from river import compose
from river import linear_model
from river import preprocessing

num = compose.SelectType(numbers.Number) | preprocessing.StandardScaler()
cat = compose.SelectType(str) | preprocessing.OneHotEncoder()
model = (num + cat) | linear_model.LogisticRegression()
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
