"""Edge cases of the federated scaler found by the federation-benefit experiment: a site with no rows, and few clients with trimming."""
import numpy as np
import pytest

from bcfl_ids.scaler import aggregate_pooled, aggregate_robust, client_stats


def stats(n, seed=0):
    return client_stats(np.random.default_rng(seed).normal(size=(n, 4)))


def test_a_client_without_rows_is_ignored_not_turned_into_nan():
    for agg in (aggregate_pooled, aggregate_robust):
        s = agg([stats(100, 0), stats(0, 1), stats(120, 2)])
        assert np.isfinite(s.mean).all() and np.isfinite(s.std).all()


def test_no_rows_anywhere_is_a_clear_error():
    with pytest.raises(ValueError, match="any training rows"):
        aggregate_pooled([stats(0), stats(0)])


def test_robust_scaler_with_few_clients_trims_less_instead_of_returning_nan():
    s = aggregate_robust([stats(100, 0), stats(100, 1), stats(100, 2)], trim=3)
    assert np.isfinite(s.mean).all() and np.isfinite(s.std).all()
