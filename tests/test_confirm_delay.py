"""Confirmation delay: plain and adaptive (strong alerts at once, weak alerts after the delay)."""
import numpy as np

from experiments_ae.lab_false_alerts import confirm, confirm_adaptive


def run_of(n_before=3, n_run=40, n_after=3):
    t = np.arange(n_before + n_run + n_after, dtype=float)          # one row per second
    sm = np.zeros(len(t), dtype=bool)
    sm[n_before : n_before + n_run] = True
    return t, sm


def test_plain_delay_starts_the_alert_d_seconds_into_the_run():
    t, sm = run_of()
    out = confirm(t, sm, 10.0)
    assert not out[:13].any() and out[13:43].all() and not out[43:].any()


def test_a_run_shorter_than_the_delay_never_alerts():
    t, sm = run_of(n_run=8)
    assert not confirm(t, sm, 10.0).any()


def test_adaptive_alerts_at_once_when_the_error_is_far_above_the_threshold():
    t, sm = run_of()
    ratio = np.full(len(t), 6.0)
    out = confirm_adaptive(t, sm, ratio, 10.0, strong=3.0, min_rows=5)
    assert out[3 + 4] and not out[3 + 3] and out[3:43].sum() == 36      # alerts from the fifth row of the run, not after 10 s


def test_adaptive_still_waits_when_the_error_is_only_just_over_the_threshold():
    t, sm = run_of()
    ratio = np.full(len(t), 1.2)
    out = confirm_adaptive(t, sm, ratio, 10.0, strong=3.0)
    assert np.array_equal(out, confirm(t, sm, 10.0))


def test_adaptive_without_strong_or_delay_is_the_plain_rule():
    t, sm = run_of()
    ratio = np.full(len(t), 9.0)
    assert np.array_equal(confirm_adaptive(t, sm, ratio, 5.0, None), confirm(t, sm, 5.0))
    assert np.array_equal(confirm_adaptive(t, sm, ratio, 0.0, 3.0), sm)
