# RemoteDataset

Base class for datasets that are stored in a remote file.

Medium and large datasets that are not part of the river package inherit from this class.

The filename doesn't have to be provided if unpack is False. Indeed in the latter case the filename will be inferred from the URL.

## Parameters

- **url**

  *Type* → `str`

  The URL the dataset is located at.
- **size**

  *Type* → `int`

  The expected download size.
- **unpack**

  *Type* → `bool`

  *Default* → `True`

  Whether to unpack the download or not.
- **filename**

  *Type* → `str | os.PathLike[str] | None`

  *Default* → `None`

  An optional name to given to the file if the file is unpacked.
- **archive\_name**

  *Type* → `str | os.PathLike[str] | None`

  *Default* → `None`

  The name to use for the downloaded archive. This is useful when the URL does not contain the archive extension.

## Attributes

- **desc**

  Return the description from the docstring.
- **is\_downloaded**

  Indicate whether or the data has been correctly downloaded.
- **path**

## Methods

> [!NOTE]
>
> **download**

> [!NOTE]
>
> **take**
>
> Iterate over the k samples.
>
> **Parameters**
>
> - **k** — `int`
