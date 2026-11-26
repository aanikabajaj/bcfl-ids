"""The optional vote over flagged rows to unfamiliar endpoints, for sparse traffic on busy devices (docs/SLOW_ATTACKER.md)."""
import numpy as np
import pytest

from live.profile import NewServerVote


def _stream(extra_from=None, browsing=False, seconds=1200):
    """A busy device: 50 unflagged rows a second to one known endpoint. From `extra_from`, 5 flagged rows a second, each to a new endpoint.
    With `browsing`, such rows are there from the start (normal for this device)."""
    t = np.arange(seconds * 50) / 50.0
    key, flag = np.ones(len(t), dtype=np.int64), np.zeros(len(t), dtype=bool)
    start = 0.0 if browsing else extra_from
    if start is not None:
        s = np.arange(start, seconds, 0.2) + 0.001
        t = np.concatenate([t, s])
        key = np.concatenate([key, 1000 + np.arange(len(s))])
        flag = np.concatenate([flag, np.ones(len(s), dtype=bool)])
        order = np.argsort(t, kind="stable")
        t, key, flag = t[order], key[order], flag[order]
    return t, key, flag


def _run(vote, t, key, flag, batch=997):
    quiet = np.ones(len(t), dtype=bool)
    return np.concatenate([vote.push(t[i:i + batch], key[i:i + batch], flag[i:i + batch], quiet[i:i + batch]) for i in range(0, len(t), batch)])


def test_sparse_new_endpoint_traffic_is_seen_on_a_busy_device():
    t, key, flag = _stream(extra_from=700.0)
    vote = NewServerVote()
    alert = _run(vote, t, key, flag)
    assert vote.minimum == 10
    assert not alert[t < 700.0].any()
    assert alert[(t > 703.0) & flag].all()                       # although these rows are under a tenth of the device's traffic


def test_result_does_not_depend_on_how_the_rows_are_batched():
    t, key, flag = _stream(extra_from=700.0)
    assert np.array_equal(_run(NewServerVote(), t, key, flag, 61), _run(NewServerVote(), t, key, flag, len(t)))


def test_a_device_that_normally_reaches_new_endpoints_learns_a_high_minimum():
    t, key, flag = _stream(browsing=True)
    vote = NewServerVote()
    alert = _run(vote, t, key, flag)
    assert vote.minimum == 150 and not alert.any()


def test_confirmed_endpoints_stop_counting():
    t, key, flag = _stream(extra_from=700.0)
    key[key >= 1000] = 7                                          # one new server instead of a new one each time
    vote = NewServerVote()
    vote.accept(np.array([7]))                                    # accepted while still learning: kept when learning ends
    assert not _run(vote, t, key, flag).any()
    assert _run(NewServerVote(), t, key, flag).any()


def test_bad_settings_are_refused():
    for bad in ({"seconds": 0}, {"learn_seconds": 0}, {"quantile": 1.5}, {"floor": 0}):
        with pytest.raises(ValueError):
            NewServerVote(**bad)
