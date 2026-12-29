# WrapperMetric

## Attributes

- **bigger\_is\_better**

  Indicate if a high value is better than a low one or not.
- **metric**

  Give access to the wrapped metric.
- **requires\_labels**
- **works\_with\_weights**

  Indicate whether the model takes into consideration the effect of sample weights.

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
> - **y\_true** — `_MetricTarget`
> - **y\_pred** — `typing.Any`
> - **args** — `typing.Any`
> - **kwargs** — `typing.Any`

> [!NOTE]
>
> **update**
>
> Update the metric.
>
> **Parameters**
>
> - **y\_true** — `_MetricTarget`
> - **y\_pred** — `typing.Any`
> - **args** — `typing.Any`
> - **kwargs** — `typing.Any`

> [!NOTE]
>
> **works\_with**
>
> Indicate whether or not a metric can work with a given model.
>
> **Parameters**
>
> - **model** — `base.Estimator`
