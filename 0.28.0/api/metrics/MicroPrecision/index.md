# MicroPrecision

Micro-average precision score.

The micro-average precision score is exactly equivalent to the micro-average recall as well as the micro-average F1 score.

## Parameters

- **cm**

  *Type* → `ConfusionMatrix | None`

  *Default* → `None`

  This parameter allows sharing the same confusion matrix between multiple metrics. Sharing a confusion matrix reduces the amount of storage and computation time.

## Attributes

- **bigger\_is\_better**

  Indicate if a high value is better than a low one or not.
- **requires\_labels**

  Indicates if labels are required, rather than probabilities.
- **works\_with\_weights**

  Indicate whether the model takes into consideration the effect of sample weights.

## Examples

```python
from river import metrics

y_true = [0, 1, 2, 2, 2]
y_pred = [0, 0, 2, 2, 1]

metric = metrics.MicroPrecision()

for yt, yp in zip(y_true, y_pred):
    metric.update(yt, yp)
    print(metric)
```

```text
MicroPrecision: 100.00%
MicroPrecision: 50.00%
MicroPrecision: 66.67%
MicroPrecision: 75.00%
MicroPrecision: 60.00%
```

## Methods

> [!NOTE]
>
> **get**
>
> Return the current value of the metric.

> [!NOTE]
>
> **is\_better\_than**
>
> Indicate if the current metric is better than another one.
>
> **Parameters**
>
> - **other** — `BaseMetric[_MetricValue]`

> [!NOTE]
>
> **revert**
>
> Revert the metric.
>
> **Parameters**
>
> - **y\_true** — `ClfTarget`
> - **y\_pred** — `typing.Any`
> - **w** — `float` — defaults to `1.0`

> [!NOTE]
>
> **update**
>
> Update the metric.
>
> **Parameters**
>
> - **y\_true** — `ClfTarget`
> - **y\_pred** — `typing.Any`
> - **w** — `float` — defaults to `1.0`

> [!NOTE]
>
> **works\_with**
>
> Indicate whether or not a metric can work with a given model.
>
> **Parameters**
>
> - **model** — `base.Estimator`

## References

- [Why are precision, recall and F1 score equal when using micro averaging in a multi-class problem?](<https://simonhessner.de/why-are-precision-recall-and-f1-score-equal-when-using-micro-averaging-in-a-multi-class-problem/>)
