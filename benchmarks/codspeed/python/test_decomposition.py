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
