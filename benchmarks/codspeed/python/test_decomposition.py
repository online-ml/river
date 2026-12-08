import math
import random

from marks import benchmark
from workloads import regression_stream

from river import decomposition


def _run(stream) -> None:
    model = decomposition.OnlinePCA(n_components=3)
    for x in stream:
        model.learn_one(x)
        model.transform_one(x)


@benchmark("decomposition")
def test_online_pca_learn_transform(benchmark) -> None:
    stream = [x for x, _ in regression_stream()]

    benchmark(_run, stream)


@benchmark("decomposition")
def test_online_pca_learn_transform_missing(benchmark) -> None:
    rng = random.Random(42)
    stream = [
        {k: math.nan if rng.random() < 0.3 else v for k, v in x.items()}
        for x, _ in regression_stream()
    ]

    benchmark(_run, stream)
