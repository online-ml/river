from marks import benchmark
from workloads import regression_stream

from river import decomposition


@benchmark("decomposition")
def test_online_pca_learn_transform(benchmark) -> None:
    stream = [x for x, _ in regression_stream()]

    def run() -> None:
        model = decomposition.OnlinePCA(n_components=3)
        for x in stream:
            model.learn_one(x)
            model.transform_one(x)

    benchmark(run)
