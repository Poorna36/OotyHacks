"""Shared open-set scoring: scores and thresholds must use the same units everywhere."""

import numpy as np
import pytest

from ooty_ml.scoring import (
    decide_bucket,
    open_set_score,
    pick_bucket_thresholds,
    thresholds_for,
)


def test_energy_is_logsumexp_not_a_similarity():
    logits = np.array([[8.0, 1.0, 0.0]])
    e = open_set_score("energy", logits, 1.0)[0]
    assert e == pytest.approx(np.log(np.exp(logits).sum()), rel=1e-6)
    assert e > 1.0  # an energy threshold can exceed 1; a cosine/MSP score cannot


def test_msp_and_knn_are_bounded():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 4))
    assert np.all(open_set_score("msp", logits, 1.0) <= 1.0)
    bank = rng.normal(size=(20, 8))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    q = rng.normal(size=(5, 8))
    s = open_set_score("cosine_knn", logits, 1.0, emb=q, bank=bank)
    assert np.all(s <= 1.0 + 1e-9)
    with pytest.raises(ValueError):
        open_set_score("cosine_knn", logits, 1.0)


def test_thresholds_for_refuses_mismatched_units():
    good = {"audio": {"score_type": "energy", "threshold_score_type": "energy", "tau_known": 7.5, "tau_unknown": 7.0}}
    assert thresholds_for(good, "audio") == ("energy", 7.5, 7.0)
    bad = {"audio": {"score_type": "energy", "threshold_score_type": "cosine_knn", "tau_known": 0.8, "tau_unknown": 0.7}}
    with pytest.raises(ValueError):
        thresholds_for(bad, "audio")
    inverted = {"audio": {"score_type": "msp", "tau_known": 0.5, "tau_unknown": 0.9}}
    with pytest.raises(ValueError):
        thresholds_for(inverted, "audio")


def test_decide_bucket_order():
    kw = {"tau_noise": 0.7, "tau_known": 0.9, "tau_unknown": 0.5}
    assert decide_bucket(p_noise=0.8, score=0.99, **kw)[0] == "noise"
    assert decide_bucket(p_noise=0.1, score=0.95, **kw)[0] == "known"
    assert decide_bucket(p_noise=0.1, score=0.6, **kw)[0] == "ambiguous"
    assert decide_bucket(p_noise=0.1, score=0.2, **kw)[0] == "unfamiliar_biological"


def test_pick_thresholds_separates_clean_scores():
    rng = np.random.default_rng(1)
    s_known = rng.normal(5.0, 0.5, 300)
    s_unk = rng.normal(1.0, 0.5, 300)
    t = pick_bucket_thresholds(s_known, s_unk)
    assert t["tau_unknown"] <= t["tau_known"]
    assert 1.0 < t["tau_known"] < 5.0
    assert t["val_objective"] > 0.99
