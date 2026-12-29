from __future__ import annotations

from river import ensemble, linear_model


def test_voting_and_stacking_accept_single_pass_iterables():
    models = [linear_model.LogisticRegression(), linear_model.LogisticRegression()]

    voting = ensemble.VotingClassifier(iter(models))
    stacking = ensemble.StackingClassifier(iter(models), linear_model.LogisticRegression())

    assert voting.models == models
    assert stacking.models == models


def test_ewa_initializes_one_weight_per_model_from_iterator():
    models = [linear_model.LinearRegression(), linear_model.LinearRegression()]

    ewa = ensemble.EWARegressor(iter(models))

    assert ewa.models == models
    assert ewa.weights == [1.0, 1.0]
