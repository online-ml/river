from __future__ import annotations

import itertools
import logging
import random

import numpy as np
import pytest

from river import checks, datasets, drift, ensemble, naive_bayes, tree


def test_groch_river_estimator_checks():
    model = ensemble.GroCHClassifier(log_level=0)

    for check in (
        checks.common.check_repr,
        checks.common.check_str,
        checks.common.check_tags,
        checks.common.check_clone_same_class,
        checks.common.check_clone_is_idempotent,
        checks.common.check_init_has_default_params_for_tests,
        checks.common.check_init_default_params_are_not_mutable,
        checks.common.check_doc,
        checks.common.check_clone_changes_memory_addresses,
        checks.common.check_mutate_can_be_idempotent,
    ):
        check(model.clone())

    binary_data = list(datasets.Phishing().take(150))
    binary_np_bool = [(x, np.bool_(y)) for x, y in binary_data]
    multiclass_data = list(datasets.ImageSegments().take(150))

    for data in (binary_data, binary_np_bool, multiclass_data):
        checks.common.check_learn_one(model.clone(), data)
        checks.common.check_pickling(model.clone(), data)
        checks.common.check_emerging_features(model.clone(), data)
        checks.common.check_disappearing_features(model.clone(), data)
        checks.clf.check_predict_proba_one(model.clone(), data)

    # Shuffle-feature invariance (use leaf_prediction='mc' on ImageSegments because
    # HoeffdingTreeClassifier's Gaussian NB underflows near 1e-298 on 19 features)
    checks.common.check_shuffle_features_no_impact(model.clone(), binary_data)
    checks.common.check_shuffle_features_no_impact(model.clone(), binary_np_bool)
    mc_groch = ensemble.GroCHClassifier(
        model=tree.HoeffdingTreeClassifier(leaf_prediction="mc"), log_level=0
    )
    checks.common.check_shuffle_features_no_impact(mc_groch, multiclass_data)

    try:
        import sklearn  # noqa: F401
    except ImportError:
        pass
    else:
        checks.check_estimator(model)


def test_groch_pre_populate_and_replacement_policies():
    data = list(datasets.Phishing().take(80))
    concept_a = data[:40]
    concept_b = data[40:]
    base_model = tree.HoeffdingTreeClassifier(leaf_prediction="nba")

    for policy in ("fifo", "least used model"):
        groch = ensemble.GroCHClassifier(
            model=base_model,
            omega=2,
            sigma=2.0,
            drift_detector=drift.binary.RDDM(n_min=20),
            pre_training_data=[(concept_a, base_model), (concept_b, base_model)],
            group_replacement_policy=policy,
            log_level=0,
        )
        assert len(groch.CH) == 2
        for x, y in data:
            groch.learn_one(x, y)
            assert groch.predict_one(x) is not None
        # Trigger eviction directly on group 0 to verify policy behavior
        g0 = groch.CH[0]
        g0["classifiers"].append(groch.c.clone())
        g0["classifiers"].append(groch.c.clone())
        groch._remove_classifier(g0)
        assert len(g0["classifiers"]) == 2


def test_groch_native_vectorized_mahalanobis_distillator():
    import pandas as pd

    from river import cluster, covariance

    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 4))
    y_vals = (X[:, 0] + X[:, 1] > 0).astype(int)
    features = ["f0", "f1", "f2", "f3"]
    cols = features + ["__label__"]
    data_mat = np.column_stack([X, y_vals.astype(np.float64)])
    emp_cov = covariance.EmpiricalCovariance(ddof=0)
    emp_cov.update_many(pd.DataFrame(data_mat, columns=cols))
    inv_cov = emp_cov.precision(cols)

    gng = cluster.GNG(lambda_=5, max_age=50, dist_metric="mahalanobis", inv_cov=inv_cov)
    dist = ensemble.TopologyDistillator(
        clusterer=gng,
        feature_subset=features,
        include_target=True,
        train_online=False,
    )
    groch = ensemble.GroCHClassifier(
        feature_subset=features,
        dist_metric="mahalanobis",
        inv_cov=inv_cov,
        distillator=dist,
        train_after_drift_evaluation=True,
        log_level=0,
    )
    for row, y in zip(X, y_vals):
        x_dict = dict(zip(features, row))
        groch.learn_one(x_dict, str(y))

    arr = groch._active_distillator.prototypes_array
    assert arr.ndim == 2 and arr.shape[1] == 5 and len(arr) >= 2
    d_self = groch._mean_nn_dist(arr, groch._active_distillator)
    assert d_self == 0.0


def test_topology_distillator_chunked_buffer_equivalence():
    stream = list(itertools.islice(datasets.synth.SEA(variant=0, seed=42), 450))
    dist_online = ensemble.TopologyDistillator(train_online=True, include_target=True)
    dist_unbounded = ensemble.TopologyDistillator(
        train_online=False, include_target=True, max_buffer_size=None
    )
    dist_chunked = ensemble.TopologyDistillator(
        train_online=False, include_target=True, max_buffer_size=100
    )

    for x, y in stream:
        dist_online.learn_one(x, int(y))
        dist_unbounded.learn_one(x, int(y))
        dist_chunked.learn_one(x, int(y))
        assert len(dist_chunked._buffer) < 100

    assert len(dist_unbounded._buffer) == 450
    assert len(dist_chunked._buffer) == 50

    arr_online = dist_online.prototypes_array
    arr_unbounded = dist_unbounded.prototypes_array
    arr_chunked = dist_chunked.prototypes_array
    assert arr_chunked.shape[1] == 4
    assert dist_chunked.clusterer._features == [0, 1, 2, "__target__"]
    assert np.array_equal(arr_online, arr_unbounded)
    assert np.array_equal(arr_unbounded, arr_chunked)

    # Lowercase string keys without feature_subset must also keep __target__ in the last column
    str_dist = ensemble.TopologyDistillator(train_online=True, include_target=True)
    for i in range(15):
        str_dist.learn_one({"x1": float(i) * 0.01, "x2": 10.0 + float(i) * 0.01}, 1)
    assert str_dist.clusterer._features == ["x1", "x2", "__target__"]
    assert np.allclose(str_dist.prototypes_array[:, -1], 1.0)

    # Non-numeric string labels with include_target=True must fail explicitly rather than drop samples
    with pytest.raises(ValueError):
        dist_online.learn_one({0: 1.0, 1: 2.0, 2: 3.0}, "path")
    with pytest.raises(ValueError):
        dist_chunked.learn_one({0: 1.0, 1: 2.0, 2: 3.0}, "path")


def test_groch_warning_less_detectors_adwin_and_page_hinkley():
    def _abrupt_recurring_sample(rng_obj: random.Random, idx: int):
        concept = ((idx - 1) // 3000) % 2
        offset = 0.0 if concept == 0 else 4.0
        x = {
            "x1": rng_obj.uniform(0.0, 1.0),
            "x2": rng_obj.uniform(0.0, 1.0),
            "x3": offset + rng_obj.uniform(0.0, 0.2),
        }
        y = int((x["x1"] + x["x2"] > 1.0) if concept == 0 else (x["x1"] + x["x2"] <= 1.0))
        return x, y

    # 1a. Default ADWIN (auto-paired ADWIN(delta=0.01) with default clock=32):
    #     verifies drifts actually transition rather than falling into false alarms.
    rng_def = random.Random(7)
    clf_adwin_default = ensemble.GroCHClassifier(
        model=naive_bayes.GaussianNB(),
        drift_detector=drift.ADWIN(delta=0.002),
        dist_metric="euclidean",
        sigma=1.5,
        theta=15,
        log_level=0,
    )
    confirmed_transitions = 0
    for i in range(1, 6501):
        x, y = _abrupt_recurring_sample(rng_def, i)
        clf_adwin_default.learn_one(x, y)
        if (
            clf_adwin_default.last_drift_at == i
            and not clf_adwin_default.last_drift_was_false_alarm
        ):
            confirmed_transitions += 1
    assert confirmed_transitions >= 2

    # 1b. ADWIN paired with warning_detector=ADWIN(delta=0.01, clock=1):
    #     verifies warning windows open ahead of clock=32 drift checks, CH populates,
    #     and recurring concepts are retrieved.
    rng = random.Random(7)
    clf_adwin = ensemble.GroCHClassifier(
        model=naive_bayes.GaussianNB(),
        drift_detector=drift.ADWIN(delta=0.002),
        warning_detector=drift.ADWIN(delta=0.01, clock=1),
        dist_metric="euclidean",
        sigma=1.5,
        theta=15,
        log_level=0,
    )
    saw_insertion = False
    saw_historical_retrieval = False
    for i in range(1, 9001):
        x, y = _abrupt_recurring_sample(rng, i)
        clf_adwin.learn_one(x, y)
        if clf_adwin.last_drift_at == i:
            if clf_adwin.last_drift_was_inserted:
                saw_insertion = True
            if clf_adwin.last_drift_was_historical:
                saw_historical_retrieval = True

    assert len(clf_adwin.CH) >= 1
    assert saw_insertion
    assert saw_historical_retrieval

    # 2. PageHinkley with high theta=500 forces early abrupt drift path on a warning-less detector:
    #    verifies the confirmed drift switches to background learner instead of discarding as false alarm.
    rng_ph = random.Random(11)
    clf_ph = ensemble.GroCHClassifier(
        model=naive_bayes.GaussianNB(),
        drift_detector=drift.PageHinkley(threshold=15.0),
        theta=500,
        log_level=0,
    )
    switched_on_early_drift = False
    for i in range(1, 2001):
        concept = 0 if i <= 1000 else 1
        x = {"x1": rng_ph.uniform(0.0, 1.0), "x2": rng_ph.uniform(0.0, 1.0)}
        y = int((x["x1"] + x["x2"] > 1.0) if concept == 0 else (x["x1"] + x["x2"] <= 1.0))
        clf_ph.learn_one(x, y)
        if (
            clf_ph.last_drift_at == i
            and i > 1000
            and clf_ph.last_drift_was_early
            and not clf_ph.last_drift_was_false_alarm
        ):
            switched_on_early_drift = True
    assert switched_on_early_drift


def test_groch_topology_non_finite_filtering_and_distillator_isolation(caplog):
    caller_dist = ensemble.TopologyDistillator(
        train_online=False, include_target=True, max_buffer_size=40
    )
    groch = ensemble.GroCHClassifier(
        model=tree.HoeffdingTreeClassifier(leaf_prediction="mc"),
        drift_detector=drift.binary.RDDM(n_min=20),
        distillator=caller_dist,
        dist_metric="euclidean",
        sigma=1.5,
        theta=10,
        log_level=1,
    )

    rng = random.Random(99)
    with caplog.at_level(logging.INFO, logger="river.ensemble.groch"):
        for i in range(1, 601):
            concept = 0 if i <= 300 else 1
            if i % 25 == 0:
                x = {"x1": float("nan"), "x2": 0.5} if i % 50 == 0 else {"x1": float("nan")}
            else:
                x = {"x1": rng.uniform(0.0, 1.0), "x2": rng.uniform(0.0, 1.0)}
            y = int((x["x1"] + x["x2"] > 1.0) if (i % 25 != 0 and concept == 0) else 0)
            if i % 25 != 0 and concept == 1:
                y = int(x["x1"] + x["x2"] <= 1.0)
            groch.learn_one(x, y)
            assert groch.predict_one(x) is not None

    # Caller-supplied distillator template must remain completely untouched
    assert caller_dist.clusterer.n_samples_seen == 0
    assert len(caller_dist._buffer) == 0

    # Direct TopologyDistillator also ignores +/-inf and None samples without buffering them
    inf_dist = caller_dist.clone()
    inf_dist.learn_one({"x1": float("inf"), "x2": float("-inf")}, 1)
    inf_dist.learn_one({"x1": None, "x2": 0.5}, 1)
    assert len(inf_dist._buffer) == 0
    assert inf_dist.clusterer.n_samples_seen == 0

    # Active and stored topologies must remain strictly finite
    active_protos = groch._active_distillator.prototypes_array
    assert len(active_protos) > 0 and np.all(np.isfinite(active_protos))
    for group in groch.CH:
        assert np.all(np.isfinite(groch._to_2d_array(group["prototypes"])))

    # Logs must emit through standard Python logging
    assert any("[GroCH t=" in rec.message for rec in caplog.records)
