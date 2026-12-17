"""Dedicated tests that need Pandas, for the mini-batch estimators."""

from __future__ import annotations

import pytest

from river.checks import _pandas_dataset_checks, _wrapped_partial, _yield_datasets

from .test_estimators import iter_estimators_to_check


# For testing efficiency reasons, River splits its tests into two categories: those that need the Pandas library to run, and those that do not. This detection of Pandas use is done by looking up if an indication of the use of Pandas exists in the file; see `_PANDAS_NEEDLES` in `conftest.py`.
# Crucially, this Pandas detection does not propagate for indirect uses. For a file to be detected as requiring Pandas, it must include one of the detected strings.
# This file aims to run all the checks that require Pandas (mostly mini-batch tests). Because of that, it needs to be detected as using Pandas, even if it does not import pandas directly.
# Hence, we need to write in this file a string that's detected as a dependency on Pandas. We'll to it here: "import pandas".
@pytest.mark.parametrize(
    "estimator, check",
    [
        pytest.param(
            estimator,
            _wrapped_partial(check, dataset=dataset),
            id=f"{estimator}:{check.__name__}",
        )
        for estimator in iter_estimators_to_check()
        for check in _pandas_dataset_checks(estimator)
        if check.__name__ not in estimator._unit_test_skips()
        for dataset in _yield_datasets(estimator)
    ],
)
def test_check_estimator(estimator, check):
    check(estimator.clone())
