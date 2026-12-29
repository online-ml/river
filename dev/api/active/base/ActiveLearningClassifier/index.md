# ActiveLearningClassifier

Base class for active learning classifiers.

## Parameters

- **classifier**

  *Type* → `base.Classifier | compose.Pipeline`

  The classifier to wrap.
- **seed**

  *Type* → `int | None`

  *Default* → `None`

  Random number generator seed for reproducibility.

## Methods

> [!NOTE]
>
> **learn\_one**
>
> Update the model with a set of features `x` and a label `y`.
>
> **Parameters**
>
> - **x** — `dict[FeatureName, Any]`
> - **y** — `ClfTarget`
> - **kwargs** — `Any`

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
> - **x** — `dict[FeatureName, Any]`
> - **kwargs** — `Any`
>
> **Returns**
>
> `dict&#91;ClfTarget, float&#93;`: A dictionary that associates a probability which each label.

> [!NOTE]
>
> **query\_one**
>
> Predict the label of `x` and indicate whether a label is needed.
>
> **Parameters**
>
> - **x** — `dict[FeatureName, Any]`
> - **kwargs** — `Any`
>
> **Returns**
>
> `tuple&#91;ClfTarget | None, bool&#93;`: The predicted label.

> [!NOTE]
>
> **query\_proba\_one**
>
> Predict the probability of each label for `x` and indicate whether a label is needed.
>
> **Parameters**
>
> - **x** — `dict[FeatureName, Any]`
> - **kwargs** — `Any`
>
> **Returns**
>
> `tuple&#91;dict&#91;ClfTarget, float&#93;, bool&#93;`: A dictionary that associates a probability which each label.
