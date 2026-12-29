# ModelSelectionClassifier

A model selector for classification.

## Parameters

- **models**

  *Type* → `Iterable[_Model]`
- **metric**

  *Type* → `metrics.base.Metric[_Target]`

## Attributes

- **best\_model**

  The current best model.
- **models**

## Methods

> [!NOTE]
>
> **learn\_one**
>
> Update the model with a set of features `x` and a label `y`.
>
> **Parameters**
>
> - **x** — `dict[base.typing.FeatureName, Any]`
> - **y** — `base.typing.ClfTarget`

> [!NOTE]
>
> **predict\_one**
>
> Predict the label of a set of features `x`.
>
> **Parameters**
>
> - **x** — `dict[base.typing.FeatureName, Any]`
> - **kwargs** — `Any`
>
> **Returns**
>
> `base.typing.ClfTarget | None`: The predicted label.

> [!NOTE]
>
> **predict\_proba\_one**
>
> Predict the probability of each label for a dictionary of features `x`.
>
> **Parameters**
>
> - **x** — `_Features`
> - **kwargs** — `Any`
>
> **Returns**
>
> `dict&#91;ClfTarget, float&#93;`: A dictionary that associates a probability which each label.
