# ROCAUC

Receiver Operating Characteristic Area Under the Curve.

By default, this metric calculates exact ROC AUC over the scores it receives. It stores one entry per distinct score and gives ties half credit. Use [`utils.Rolling`](<https://riverml.xyz/0.28.0/api/utils/Rolling>) to limit the metric to a window of recent observations.

## Parameters

- **n\_thresholds**

  *Type* → `int | None`

  *Default* → `None`

  Deprecated. Use the fixed-threshold approximation for scores in `\[0, 1\]`. Use `decimals` to round scores.
- **pos\_val**

  *Type* → `ClfTarget`

  *Default* → `True`

  Value to treat as "positive".
- **decimals**

  *Type* → `int | None`

  *Default* → `None`

  Round each score to this number of decimal places before calculating AUC. Lower precision can reduce memory use by reducing the number of distinct scores.

## Attributes

- **bigger\_is\_better**

  Indicate if a high value is better than a low one or not.
- **decimals**
- **requires\_labels**

  Indicates if labels are required, rather than probabilities.
- **works\_with\_weights**

  Indicate whether the model takes into consideration the effect of sample weights.

## Examples

```python
from river import base, metrics

y_true = [ 0,  0,   1,  1]
y_pred = [.1, .4, .35, .8]

metric = metrics.ROCAUC()

for yt, yp in zip(y_true, y_pred):
    metric.update(yt, yp)

metric
```

```text
ROCAUC: 75.00%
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
> - **y\_pred** — `float | dict[ClfTarget, float]`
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
> - **y\_pred** — `float | dict[ClfTarget, float]`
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
