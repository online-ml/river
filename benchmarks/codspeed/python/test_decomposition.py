from marks import benchmark
from workloads import regression_stream

from river import decomposition


@benchmark("decomposition")
def test_online_svd_learn_transform(benchmark) -> None:
    stream = [x for x, _ in regression_stream()]

    def run() -> None:
        model = decomposition.OnlineSVD(n_components=2, seed=42)
        for x in stream:
            model.learn_one(x)
            model.transform_one(x)

    benchmark(run)


@benchmark("decomposition")
def test_online_dmd_learn_transform(benchmark) -> None:
    stream = [x for x, _ in regression_stream()]

    def run() -> None:
        model = decomposition.OnlineDMD(r=2, seed=42)
        for x in stream:
            model.learn_one(x)
            model.transform_one(x)

    benchmark(run)


@benchmark("decomposition")
def test_online_dmdwc_learn_predict(benchmark) -> None:
    stream = [(x, {"u": y}) for x, y in regression_stream()]

    def run() -> None:
        model = decomposition.OnlineDMDwC(p=2, q=1, seed=42)
        for x, u in stream:
            model.learn_one(x, u=u)
            model.predict_one(x, u=u)

    benchmark(run)
