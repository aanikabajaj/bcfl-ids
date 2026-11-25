"""Helpers of the federation-benefit experiment: client construction and score() on a model that produced NaN."""
import numpy as np

from experiments_ae import fed_benefit as fb


def test_client_holds_out_validation_rows_and_has_no_attack_rows():
    x = np.random.default_rng(0).normal(size=(400, 115)).astype(np.float32)
    c = fb.client(3, x, seed=1)
    assert len(c.x_train) + len(c.x_val_benign) == 400 and len(c.x_val_benign) >= 50
    assert len(c.x_attack) == 0 and c.device == 3


def test_score_reports_a_diverged_model_instead_of_crashing():
    class Bad:
        pass

    x = np.zeros((10, 115), np.float32)
    y = np.zeros(10, np.int16)
    t = np.arange(10.0)
    keep = np.ones(10, bool)
    import experiments_ae.fed_benefit as m
    orig = m.row_errors
    m.row_errors = lambda model, rows: np.full(len(rows), np.nan)
    try:
        class S:
            def apply(self, a):
                return a
        out = m.score(Bad(), S(), 1.0, (x, y, t, keep))
    finally:
        m.row_errors = orig
    assert out["diverged"] is True and np.isnan(out["auc"])
