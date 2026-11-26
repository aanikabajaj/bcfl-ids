"""The optional vote on how much a device sends each familiar server (docs/KNOWN_SERVER.md)."""
import numpy as np
import pytest

from live.profile import ServerVolumeVote


def _stream(extra=False, other_key=False, seconds=1200.0):
    """A quiet device: one 100-byte packet to server 1 every 5 s. With `extra`, from 1000 s also 5 packets of 1200 bytes a second."""
    t = np.arange(0.0, seconds, 5.0)
    key, size = np.ones(len(t), dtype=np.int64), np.full(len(t), 100.0)
    if extra:
        s = np.arange(1000.0, seconds, 0.2) + 0.001
        t = np.concatenate([t, s])
        key = np.concatenate([key, np.full(len(s), 2 if other_key else 1, dtype=np.int64)])
        size = np.concatenate([size, np.full(len(s), 1200.0)])
        order = np.argsort(t, kind="stable")
        t, key, size = t[order], key[order], size[order]
    return t, key, np.ones(len(t), dtype=bool), size


def _run(vote, t, key, sent, size, batch=137):
    quiet = np.ones(len(t), dtype=bool)
    return np.concatenate([vote.push(t[i:i + batch], key[i:i + batch], sent[i:i + batch], size[i:i + batch], quiet[i:i + batch]) for i in range(0, len(t), batch)])


def test_extra_upload_to_a_familiar_server_alerts():
    t, key, sent, size = _stream(extra=True)
    alert = _run(ServerVolumeVote(), t, key, sent, size)
    assert not alert[t < 1000.0].any()
    assert alert[t > 1011.0].all()


def test_normal_traffic_and_received_traffic_do_not_alert():
    t, key, sent, size = _stream()
    assert not _run(ServerVolumeVote(), t, key, sent, size).any()
    t, key, sent, size = _stream(extra=True)
    assert not _run(ServerVolumeVote(), t, key, size < 1000.0, size).any()          # the same bytes, received instead of sent


def test_servers_not_used_while_learning_are_ignored():
    t, key, sent, size = _stream(extra=True, other_key=True)
    assert not _run(ServerVolumeVote(), t, key, sent, size).any()


def test_bad_settings_are_refused():
    for bad in ({"seconds": 0}, {"learn_seconds": 5}, {"factor": 0.5}, {"floor_packets": 0}, {"hold": 0}):
        with pytest.raises(ValueError):
            ServerVolumeVote(**bad)
