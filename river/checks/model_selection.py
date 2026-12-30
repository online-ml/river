from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

from river.base import Estimator
from river.base.typing import Learner, Predictor

if TYPE_CHECKING:
    from river.base.typing import Dataset
    from river.model_selection.base import ModelSelector


def check_model_selection_order_does_not_matter(
    model: ModelSelector[Estimator, Any], dataset: Dataset
) -> None:
    assert isinstance(model, Estimator)
    assert isinstance(model, Predictor)
    assert isinstance(model, Learner)

    best_params = []
    candidates: list[Estimator] = model.models
    permutations = list(itertools.permutations(candidates))
    datasets = itertools.tee(dataset, len(permutations))

    for permutation, samples in zip(permutations, datasets):
        models = [candidate.clone() for candidate in permutation]
        clone = model.clone(new_params={"models": models})
        for x, y in samples:
            clone.predict_one(x)
            clone.learn_one(x, y)
        best_model = clone.best_model
        assert best_model is not None
        best_params.append(best_model._get_params())

    # Check that the best params are always the same
    assert all(params == best_params[0] for params in best_params)
