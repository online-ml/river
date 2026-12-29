# ForecastingMetric

## Methods

> [!NOTE]
>
> **get**
>
> Return the current performance along the horizon.
>
> **Returns**
>
> `list&#91;float&#93; | float`: The current performance.

> [!NOTE]
>
> **update**
>
> Update the metric at each step along the horizon.
>
> **Parameters**
>
> - **y\_true** — `Iterable[float]`
> - **y\_pred** — `Iterable[float]`
