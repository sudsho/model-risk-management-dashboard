import numpy as np

from src.mrm.challenger import compare


def test_challenger_beats_champion():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.1, size=1500)
    base = rng.normal(0, 1, size=1500)
    champ = 1 / (1 + np.exp(-(0.6 * y + 0.4 * base)))
    chal = 1 / (1 + np.exp(-(1.4 * y + 0.3 * base)))
    rep = compare(y, champ, chal, n_bootstrap=100)
    assert rep.challenger_auc > rep.champion_auc
    assert rep.auc_lift > 0
    assert rep.verdict in {"pass", "warn"}


def test_challenger_worse_flags_fail():
    rng = np.random.default_rng(4)
    y = rng.binomial(1, 0.1, size=1500)
    base = rng.normal(0, 1, size=1500)
    champ = 1 / (1 + np.exp(-(1.4 * y + 0.3 * base)))
    chal = 1 / (1 + np.exp(-(0.2 * y + rng.normal(0, 1, 1500))))
    rep = compare(y, champ, chal, n_bootstrap=100)
    assert rep.auc_lift < 0
    assert rep.verdict == "fail"


def test_business_kpi_populated():
    rng = np.random.default_rng(5)
    y = rng.binomial(1, 0.1, size=1000)
    a = rng.uniform(size=1000)
    b = rng.uniform(size=1000)
    rep = compare(y, a, b, cutoff=0.5, loss_given_default=1.0, n_bootstrap=50)
    assert 0 <= rep.approval_rate_champion <= 1
    assert rep.expected_loss_challenger >= 0
