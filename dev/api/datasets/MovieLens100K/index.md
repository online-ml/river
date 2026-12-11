# MovieLens100K

MovieLens 100K dataset.

MovieLens datasets were collected by the GroupLens Research Project at the University of Minnesota. This dataset consists of 100,000 ratings (1-5) from 943 users on 1682 movies. Each user has rated at least 20 movies. User and movie information are provided. The data was collected through the MovieLens web site (movielens.umn.edu) during the seven-month period from September 19th, 1997 through April 22nd, 1998.

## Parameters

- **unpack\_user\_and\_item**

  *Type* → `bool`

  *Default* → `False`

  Whether or not the user and item should be extracted from the context and included as extra keyword arguments.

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

## References

- [The MovieLens Datasets: History and Context](<http://dx.doi.org/10.1145/2827872>)
