from __future__ import annotations

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pytest
from sklearn import naive_bayes as sk_naive_bayes

from river import compose, feature_extraction, naive_bayes
from tests.frames import FRAME_BACKENDS, FrameBackend


def river_models():
    """List of Naive Bayes models to test."""
    yield from [
        naive_bayes.MultinomialNB,
        naive_bayes.BernoulliNB,
        naive_bayes.ComplementNB,
    ]


def sklearn_models():
    """List the mappings between Naives Bayes river models and sklearn models."""
    yield from [
        (naive_bayes.MultinomialNB, sk_naive_bayes.MultinomialNB),
        (naive_bayes.BernoulliNB, sk_naive_bayes.BernoulliNB),
        (naive_bayes.ComplementNB, sk_naive_bayes.ComplementNB),
    ]


def yield_dataset():
    """Incremental dataset."""
    yield from [
        ("Chinese Beijing Chinese", "yes"),
        ("Chinese Chinese Shanghai", "yes"),
        ("Chinese Macao", "yes"),
        ("Tokyo Japan Chinese", "no"),
    ]


def yield_batch_dataset():
    """Batch dataset."""
    for x, y in yield_dataset():
        yield pd.Series([x]), pd.Series([y])


def yield_unseen_data():
    yield from [
        "Chinese Beijing Chinese",
        "Chinese Chinese Shanghai",
        "Chinese Macao",
        "Tokyo Japan Chinese",
        "new unseen data",
        "Taiwanese Taipei",
        "Chinese ShanghaiShanghai",
        "Chinese",
        "Tokyo Macao",
        "Tokyo Tokyo",
        "Macao Macao new",
        "new",
    ]


def yield_batch_unseen_data():
    yield from [pd.Series(x) for x in yield_unseen_data()]


@pytest.mark.parametrize(
    "columns",
    [pd.Index(["first", "second"]), pd.Index([("a", "b"), ("b", "c")], tupleize_cols=False)],
)
def test_complement_nb_learns_the_same_counts_from_dense_and_sparse_frames(
    columns: pd.Index,
) -> None:
    X = pd.DataFrame([[2, 0], [0, 3], [1, 0], [0, 2]], columns=columns)
    y = pd.Series(["a", "b", "a", "b"])
    sparse_X = X.astype(pd.SparseDtype(int, 0))

    dense = naive_bayes.ComplementNB()
    sparse = naive_bayes.ComplementNB()
    dense.learn_many(X, y)
    sparse.learn_many(sparse_X, y)

    assert dense.class_counts == sparse.class_counts
    assert dense.feature_counts == sparse.feature_counts
    np.testing.assert_allclose(
        nw.from_native(dense.predict_proba_many(X), eager_only=True).to_numpy(),
        nw.from_native(sparse.predict_proba_many(sparse_X), eager_only=True).to_numpy(),
    )


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(
            compose.Pipeline(
                ("tokenize", feature_extraction.BagOfWords(lowercase=False)),
                ("model", model(alpha=alpha)),
            ),
            id=f"{model.__name__} - {alpha}",
        )
        for model in river_models()
        for alpha in [alpha for alpha in range(1, 4)]
    ],
)
def test_learn_one_methods(model):
    """Assert that the methods of the Naives Bayes class behave correctly."""
    assert model.predict_proba_one("not fitted yet") == {}
    assert model.predict_one("not fitted yet") is None

    for x, y in yield_dataset():
        model.learn_one(x, y)

    # Check class methods.
    if isinstance(model["model"], naive_bayes.ComplementNB) or isinstance(
        model["model"], naive_bayes.MultinomialNB
    ):
        assert model["model"]._more_tags() == {"positive input"}
    assert model["model"]._multiclass


@pytest.mark.parametrize(
    "model, batch_model",
    [
        pytest.param(
            compose.Pipeline(
                ("tokenize", feature_extraction.BagOfWords(lowercase=False)),
                ("model", model(alpha=alpha)),
            ),
            compose.Pipeline(
                ("tokenize", feature_extraction.BagOfWords(lowercase=False)),
                ("model", model(alpha=alpha)),
            ),
            id=f"{model.__name__} - {alpha}",
        )
        for model in river_models()
        for alpha in [alpha for alpha in range(1, 4)]
    ],
)
def test_learn_many_vs_learn_one(model, batch_model):
    """Assert that the Naive Bayes river models provide the same results when learning in
    incremental and mini-batch modes. The models tested are MultinomialNB, BernoulliNB and
    ComplementNB with different alpha parameters..
    """
    for x, y in yield_dataset():
        model.learn_one(x, y)

    for x, y in yield_batch_dataset():
        batch_model.learn_many(x, y)

    assert model["model"].p_class("yes") == batch_model["model"].p_class("yes")
    assert model["model"].p_class("no") == batch_model["model"].p_class("no")

    # Assert batch and incremental models give same results
    for x, x_batch in zip(yield_unseen_data(), yield_batch_unseen_data()):
        assert model.predict_proba_one(x)["yes"] == pytest.approx(
            batch_model.predict_proba_many(x_batch)["yes"][0]
        )

        assert model.predict_proba_one(x)["no"] == pytest.approx(
            batch_model.predict_proba_many(x_batch)["no"][0]
        )

    # Assert class probabilities are the same when training Naive Bayes in pure online and in batch.
    assert model["model"].p_class("yes") == batch_model["model"].p_class("yes")
    assert model["model"].p_class("no") == batch_model["model"].p_class("no")

    # Assert conditional probabilities are the same when training Naive Bayes in pure online and
    # in batch.
    if isinstance(model["model"], naive_bayes.BernoulliNB) or isinstance(
        model["model"], naive_bayes.MultinomialNB
    ):
        inc_cp = model["model"].p_feature_given_class
        batch_cp = batch_model["model"].p_feature_given_class

        assert inc_cp("Chinese", "yes") == batch_cp("Chinese", "yes")
        assert inc_cp("Tokyo", "yes") == batch_cp("Tokyo", "yes")
        assert inc_cp("Japan", "yes") == batch_cp("Japan", "yes")
        assert inc_cp("Chinese", "no") == batch_cp("Chinese", "no")
        assert inc_cp("Tokyo", "no") == batch_cp("Tokyo", "no")
        assert inc_cp("Japan", "no") == batch_cp("Japan", "no")
        assert inc_cp("unseen", "yes") == batch_cp("unseen", "yes")

    assert model["model"].class_counts == batch_model["model"].class_counts
    assert model["model"].feature_counts == batch_model["model"].feature_counts

    if isinstance(model["model"], naive_bayes.ComplementNB) or isinstance(
        model["model"], naive_bayes.MultinomialNB
    ):
        assert model["model"].class_totals == batch_model["model"].class_totals

    if isinstance(model["model"], sk_naive_bayes.ComplementNB):
        assert model["model"].feature_totals == batch_model["model"].feature_totals


@pytest.mark.parametrize(
    "batch_model",
    [
        pytest.param(
            compose.Pipeline(
                ("tokenize", feature_extraction.BagOfWords(lowercase=False)),
                ("model", model(alpha=alpha)),
            ),
            id=f"{model.__name__} - {alpha}",
        )
        for model in river_models()
        for alpha in [alpha for alpha in range(1, 4)]
    ],
)
def test_learn_many_not_fit(batch_model):
    """Ensure that Naives Bayes models return an empty DataFrame when not yet fitted. Also check
    that the predict_proba_many method keeps the index.
    """
    assert batch_model.predict_proba_many(
        pd.Series(["new", "unseen"], index=["river", "rocks"])
    ).equals(pd.DataFrame(index=["river", "rocks"]))

    assert batch_model.predict_many(pd.Series(["new", "unseen"], index=["river", "rocks"])).equals(
        pd.DataFrame(index=["river", "rocks"])
    )


@pytest.mark.parametrize(
    "model, sk_model, bag",
    [
        pytest.param(
            compose.Pipeline(
                ("tokenize", feature_extraction.BagOfWords(lowercase=False)),
                ("model", model(alpha=alpha)),
            ),
            sk_model(alpha=alpha),
            feature_extraction.BagOfWords(lowercase=False),
            id=f"{model.__name__} - {alpha}",
        )
        for model, sk_model in sklearn_models()
        for alpha in [alpha for alpha in range(1, 4)]
    ],
)
def test_river_vs_sklearn(model, sk_model, bag):
    """Assert that river Naive Bayes models and sklearn Naive Bayes models provide the same results
    when the input data are the same. Also check that the behaviour of Naives Bayes models are the
    same with dense and sparse dataframe. Models tested are MultinomialNB, BernoulliNB and
    ComplementNB with different alpha parameters.
    """
    for x, y in yield_batch_dataset():
        model.learn_many(x, y)

    X = pd.concat([x for x, _ in yield_batch_dataset()])
    y = pd.concat([y for _, y in yield_batch_dataset()])

    sk_model = sk_model.fit(X=bag.transform_many(X), y=y)

    # Assert river produce same results as sklearn using sparse dataframe:
    for sk_preds, river_preds in zip(
        sk_model.predict_proba(bag.transform_many(X)),
        model.predict_proba_many(X).values,
    ):
        for sk_pred, river_pred in zip(sk_preds, river_preds):
            assert river_pred == pytest.approx(1 - sk_pred) or river_pred == pytest.approx(sk_pred)

    # Assert river produce same results as sklearn using dense dataframe:
    for sk_preds, river_preds in zip(
        sk_model.predict_proba(bag.transform_many(X).sparse.to_dense()),
        model["model"].predict_proba_many(bag.transform_many(X).sparse.to_dense()).values,
    ):
        for sk_pred, river_pred in zip(sk_preds, river_preds):
            assert river_pred == pytest.approx(1 - sk_pred) or river_pred == pytest.approx(sk_pred)


MULTINOMIAL_X = {
    "Chinese": [2, 2, 1, 1],
    "Beijing": [1, 0, 0, 0],
    "Shanghai": [0, 1, 0, 0],
    "Macao": [0, 0, 1, 0],
    "Tokyo": [0, 0, 0, 1],
    "Japan": [0, 0, 0, 1],
}
MULTINOMIAL_Y = ["yes", "yes", "maybe", "no"]
MULTINOMIAL_TEST = {
    "Chinese": [0, 1, 2],
    "Beijing": [0, 0, 1],
    "Shanghai": [0, 1, 0],
    "Macao": [0, 0, 0],
    "Tokyo": [1, 0, 0],
    "Japan": [1, 0, 0],
    "Taipei": [1, 1, 0],
}


def test_multinomial_predict_many_backend_agnostic(frame_backend: FrameBackend):
    pandas = FRAME_BACKENDS["pandas"]()

    reference = naive_bayes.MultinomialNB(alpha=1)
    reference.learn_many(pandas.frame(MULTINOMIAL_X), pandas.series(MULTINOMIAL_Y))
    expected_proba = nw.from_native(
        reference.predict_proba_many(pandas.frame(MULTINOMIAL_TEST)),
        eager_only=True,
    )
    expected_pred = nw.from_native(
        reference.predict_many(pandas.frame(MULTINOMIAL_TEST)),
        series_only=True,
        pass_through=True,
    )
    assert isinstance(expected_pred, nw.Series)

    model = naive_bayes.MultinomialNB(alpha=1)
    model.learn_many(frame_backend.frame(MULTINOMIAL_X), frame_backend.series(MULTINOMIAL_Y))

    native_test = frame_backend.frame(MULTINOMIAL_TEST)
    got_proba_native = model.predict_proba_many(native_test)
    got_pred_native = model.predict_many(native_test)

    assert type(got_proba_native) is type(native_test)
    assert type(got_pred_native) is type(frame_backend.series(MULTINOMIAL_Y))

    got_proba = nw.from_native(got_proba_native, eager_only=True)
    got_pred = nw.from_native(got_pred_native, series_only=True, pass_through=True)
    assert isinstance(got_pred, nw.Series)

    assert got_proba.columns == expected_proba.columns
    np.testing.assert_allclose(got_proba.to_numpy(), expected_proba.to_numpy())
    assert got_pred.to_list() == expected_pred.to_list()


def test_multinomial_predict_many_not_fit_backend_agnostic(frame_backend: FrameBackend):
    X = frame_backend.frame({"Chinese": [1, 0], "Tokyo": [0, 1]})
    model = naive_bayes.MultinomialNB()

    proba = model.predict_proba_many(X)
    pred = model.predict_many(X)

    assert type(proba) is type(X)
    assert type(pred) is type(X)
    assert nw.from_native(proba, eager_only=True).columns == []
    pred_frame = nw.from_native(pred, eager_only=True, pass_through=True)
    assert isinstance(pred_frame, nw.DataFrame)
    assert pred_frame.columns == []


def test_gaussian_learn_many_vs_learn_one():
    X = pd.DataFrame(
        [
            {-1: -1.0, 1: -1.0},
            {-1: -2.0, 1: -1.0},
            {-1: -3.0},
            {-1: 1.0, 1: 1.0},
            {-1: 2.0, 1: 1.0},
            {-1: 3.0, 1: 2.0},
        ]
    )
    y = pd.Series([1, 1, 1, 2, 2, 2])

    model = naive_bayes.GaussianNB()
    batch_model = naive_bayes.GaussianNB()

    for _, row in X.iterrows():
        x = row.dropna().to_dict()
        model.learn_one(x, y.loc[row.name])

    batch_model.learn_many(X, y)

    assert batch_model.class_counts == model.class_counts
    assert batch_model.gaussians.keys() == model.gaussians.keys()

    for c, gaussians in model.gaussians.items():
        assert batch_model.gaussians[c].keys() == gaussians.keys()
        for i, gaussian in gaussians.items():
            batch_gaussian = batch_model.gaussians[c][i]
            assert batch_gaussian.n_samples == gaussian.n_samples
            assert batch_gaussian.mu == pytest.approx(gaussian.mu)
            assert batch_gaussian.sigma == pytest.approx(gaussian.sigma)

    X_unseen = pd.DataFrame(
        [
            {-1: -0.8, 1: -1.0},
            {-1: 2.8, 1: 1.5},
            {1: -1.0},
            {-1: 4.0, 2: 10.0},
        ],
        index=["a", "b", "c", "d"],
    )

    batch_proba = batch_model.predict_proba_many(X_unseen)

    assert batch_proba.index.tolist() == X_unseen.index.tolist()
    assert batch_proba.columns.tolist() == [1, 2]
    assert batch_model.predict_many(X_unseen).tolist() == [
        batch_model.predict_one(row.dropna().to_dict()) for _, row in X_unseen.iterrows()
    ]

    for i, row in X_unseen.iterrows():
        proba_one = model.predict_proba_one(row.dropna().to_dict())
        assert batch_proba.loc[i, 1] == pytest.approx(proba_one[1])
        assert batch_proba.loc[i, 2] == pytest.approx(proba_one[2])


def test_gaussian_learn_many_sparse():
    X = pd.DataFrame({0: [-1.0, -2.0, 1.0, 2.0], 1: [-1.0, -1.0, 1.0, 1.0]}).astype(
        pd.SparseDtype(float, 0.0)
    )
    y = pd.Series(["a", "a", "b", "b"])

    model = naive_bayes.GaussianNB()
    batch_model = naive_bayes.GaussianNB()

    for x, yi in zip(X.sparse.to_dense().to_dict(orient="records"), y):
        model.learn_one(x, yi)

    batch_model.learn_many(X, y)

    assert batch_model.predict_proba_many(X).equals(model.predict_proba_many(X.sparse.to_dense()))


def test_gaussian_learn_many_sklearn_partial_fit():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        np.vstack(
            [
                rng.normal(loc=[-1.0, 0.0], scale=[1.2, 0.8], size=(200, 2)),
                rng.normal(loc=[1.0, 0.5], scale=[1.2, 0.8], size=(200, 2)),
            ]
        )
    )
    y = pd.Series(["a"] * 200 + ["b"] * 200)
    classes = np.array(["a", "b"])
    order = rng.permutation(len(X))
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    X_test = pd.DataFrame([[-1.0, 0.0], [1.0, 0.5], [0.0, 0.25], [-0.2, 0.1], [0.2, 0.3]])

    model = naive_bayes.GaussianNB()
    sk_model = sk_naive_bayes.GaussianNB(var_smoothing=0.0)

    for start in range(0, len(X), 50):
        X_batch = X.iloc[start : start + 50]
        y_batch = y.iloc[start : start + 50]
        model.learn_many(X_batch, y_batch)
        sk_model.partial_fit(X_batch, y_batch, classes=classes)

        river_means = np.array([[model.gaussians[c][i].mu for i in X.columns] for c in classes])
        river_priors = np.array([model.p_class(c) for c in classes])

        np.testing.assert_allclose(river_means, sk_model.theta_)
        np.testing.assert_allclose(river_priors, sk_model.class_prior_)
        assert model.predict_many(X_test).tolist() == sk_model.predict(X_test).tolist()
        np.testing.assert_allclose(
            model.predict_proba_many(X_test)[classes].to_numpy(),
            sk_model.predict_proba(X_test),
            atol=2e-2,
        )


def test_gaussian_learn_many_not_fit():
    model = naive_bayes.GaussianNB()
    X = pd.DataFrame([{0: 1.0}, {0: 2.0}], index=["river", "rocks"])

    assert model.predict_proba_many(X).equals(pd.DataFrame(index=["river", "rocks"]))
    assert model.predict_many(X).equals(pd.DataFrame(index=["river", "rocks"]))


def yield_categorical_dataset():
    """Categorical dataset with two features and two classes."""
    yield from [
        ({"outlook": "sunny", "temp": "hot"}, "no"),
        ({"outlook": "sunny", "temp": "hot"}, "no"),
        ({"outlook": "sunny", "temp": "mild"}, "no"),
        ({"outlook": "sunny", "temp": "cool"}, "no"),
        ({"outlook": "rainy", "temp": "cool"}, "yes"),
        ({"outlook": "rainy", "temp": "cool"}, "yes"),
        ({"outlook": "rainy", "temp": "mild"}, "yes"),
        ({"outlook": "rainy", "temp": "hot"}, "yes"),
        ({"outlook": "overcast", "temp": "cool"}, "yes"),
        ({"outlook": "overcast", "temp": "mild"}, "yes"),
        ({"outlook": "overcast", "temp": "mild"}, "yes"),
        ({"outlook": "overcast", "temp": "hot"}, "yes"),
    ]


def yield_categorical_batch_dataset():
    """Batch version of the categorical dataset."""
    X = pd.DataFrame([x for x, _ in yield_categorical_dataset()])
    y = pd.Series([y for _, y in yield_categorical_dataset()])
    return X, y


def test_categorical_learn_many_vs_learn_one():
    model = naive_bayes.CategoricalNB()
    batch_model = naive_bayes.CategoricalNB()

    for x, y in yield_categorical_dataset():
        model.learn_one(x, y)

    X, y = yield_categorical_batch_dataset()
    batch_model.learn_many(X, y)

    assert batch_model.class_counts == model.class_counts
    assert batch_model.feature_counts == model.feature_counts

    for x, _ in yield_categorical_dataset():
        assert model.predict_proba_one(x) == pytest.approx(batch_model.predict_proba_one(x))


def test_categorical_learn_many_sparse():
    X, y = yield_categorical_batch_dataset()
    X_sparse = X.astype(pd.SparseDtype(str, pd.NA))

    model = naive_bayes.CategoricalNB()
    batch_model = naive_bayes.CategoricalNB()

    model.learn_many(X, y)
    batch_model.learn_many(X_sparse, y)

    assert model.feature_counts == batch_model.feature_counts
    assert model.class_counts == batch_model.class_counts


def test_categorical_river_vs_sklearn():
    X, y = yield_categorical_batch_dataset()

    model = naive_bayes.CategoricalNB(alpha=1.0)
    sk_model = sk_naive_bayes.CategoricalNB(alpha=1.0)

    model.learn_many(X, y)

    outlook_map = {"sunny": 0, "rainy": 1, "overcast": 2}
    temp_map = {"hot": 0, "mild": 1, "cool": 2}
    X_sk = pd.DataFrame(
        {
            "outlook": X["outlook"].map(outlook_map),
            "temp": X["temp"].map(temp_map),
        }
    )
    sk_model.fit(X_sk, y)

    unseen = pd.DataFrame(
        [
            {"outlook": "sunny", "temp": "mild"},
            {"outlook": "rainy", "temp": "cool"},
            {"outlook": "overcast", "temp": "mild"},
        ]
    )
    X_unseen_sk = pd.DataFrame(
        {
            "outlook": unseen["outlook"].map(outlook_map),
            "temp": unseen["temp"].map(temp_map),
        }
    )

    river_proba = model.predict_proba_many(unseen)
    sk_proba = sk_model.predict_proba(X_unseen_sk)

    np.testing.assert_allclose(river_proba.values, sk_proba, rtol=1e-12, atol=1e-12)


def test_categorical_learn_many_not_fit():
    model = naive_bayes.CategoricalNB()
    X = pd.DataFrame([{"outlook": "sunny", "temp": "mild"}], index=["river"])

    assert model.predict_proba_many(X).equals(pd.DataFrame(index=["river"]))
    assert model.predict_many(X).equals(pd.DataFrame(index=["river"]))
