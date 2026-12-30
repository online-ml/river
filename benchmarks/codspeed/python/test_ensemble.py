from marks import heavy
from workloads import N_PREDICT, binary_stream, high_dim_stream, regression_stream

from river import ensemble, tree


@heavy("ensemble")
def test_bagging_learn(benchmark) -> None:
    stream = binary_stream(500)

    def run() -> None:
        model = ensemble.BaggingClassifier(tree.HoeffdingTreeClassifier(), n_models=5, seed=42)
        for x, y in stream:
            model.learn_one(x, y)

    benchmark(run)


@heavy("ensemble")
def test_srp_learn(benchmark) -> None:
    stream = binary_stream(300)

    def run() -> None:
        model = ensemble.SRPClassifier(n_models=3, seed=42)
        for x, y in stream:
            model.learn_one(x, y)

    benchmark(run)


@heavy("ensemble")
def test_srp_classifier_predict(benchmark) -> None:
    stream = high_dim_stream(500)
    model = ensemble.SRPClassifier(n_models=3, seed=42)
    for x, y in stream:
        model.learn_one(x, y)
    xs = [x for x, _ in stream[:N_PREDICT]]

    def run() -> None:
        for x in xs:
            model.predict_proba_one(x)

    benchmark(run)


@heavy("ensemble")
def test_srp_regressor_learn(benchmark) -> None:
    stream = regression_stream(500)

    def run() -> None:
        model = ensemble.SRPRegressor(n_models=3, seed=42)
        for x, y in stream:
            model.learn_one(x, y)

    benchmark(run)


@heavy("ensemble")
def test_srp_regressor_predict(benchmark) -> None:
    stream = regression_stream(500)
    model = ensemble.SRPRegressor(n_models=3, seed=42)
    for x, y in stream:
        model.learn_one(x, y)
    xs = [x for x, _ in stream[:N_PREDICT]]

    def run() -> None:
        for x in xs:
            model.predict_one(x)

    benchmark(run)


@heavy("ensemble")
def test_adwin_bagging_learn(benchmark) -> None:
    stream = binary_stream(500)

    def run() -> None:
        model = ensemble.ADWINBaggingClassifier(tree.HoeffdingTreeClassifier(), n_models=5, seed=42)
        for x, y in stream:
            model.learn_one(x, y)

    benchmark(run)
