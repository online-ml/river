# Dataset

Base class for all datasets.

All datasets inherit from this class, be they stored in a file or generated on the fly.

## Parameters

- **task**

  *Type* → `str`

  Type of task the dataset is meant for. Should be one of the following: - "Regression" - "Binary classification" - "Multi-class classification" - "Multi-output binary classification" - "Multi-output regression"
- **n\_features**

  *Type* → `int`

  Number of features in the dataset.
- **n\_samples**

  *Type* → `int | None`

  *Default* → `None`

  Number of samples in the dataset.
- **n\_classes**

  *Type* → `int | None`

  *Default* → `None`

  Number of classes in the dataset, only applies to classification datasets.
- **n\_outputs**

  *Type* → `int | None`

  *Default* → `None`

  Number of outputs the target is made of, only applies to multi-output datasets.
- **sparse**

  *Type* → `bool`

  *Default* → `False`

  Whether the dataset is sparse or not.

## Attributes

- **desc**

  Return the description from the docstring.

## Methods

> [!NOTE]
>
> **take**
>
> Iterate over the k samples.
>
> **Parameters**
>
> - **k** — `int`
