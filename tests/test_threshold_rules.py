"""The pooled threshold rule: the q-quantile of all sites' normal errors, computed from histograms so no row leaves a site."""
import numpy as np
import pytest

from bcfl_ae.detect import HIST_EDGES, DetectParams, agree_threshold, client_error_stats, pooled_quantile
from bcfl_ae.model import Autoencoder, initial_weights
from bcfl_ids.model import load_flat
from bcfl_ids.scaler import Scale


def stats_of(errs):
    return {"mean": float(errs.mean()), "std": float(errs.std()), "q": {"0.99": float(np.quantile(errs, 0.99))}, "n": len(errs),
            "hist": np.histogram(errs, bins=HIST_EDGES)[0].tolist()}


def sites(seed=0):
    r = np.random.default_rng(seed)
    return [r.lognormal(mean=m, sigma=0.8, size=n) for m, n in ((-3.0, 4000), (-1.5, 2500), (0.0, 800), (-2.0, 5000))]


@pytest.mark.parametrize("q", [0.99, 0.995, 0.999])
def test_pooled_quantile_from_histograms_matches_the_exact_pooled_quantile(q):
    errs = sites()
    got = pooled_quantile([stats_of(e) for e in errs], q)
    want = float(np.quantile(np.concatenate(errs), q))
    assert abs(got - want) / want < 0.03          # bins are 2.3% wide


def test_agree_threshold_uses_the_pooled_rule_when_asked_and_the_vote_otherwise():
    st = [stats_of(e) for e in sites(1)]
    pooled = agree_threshold(st, DetectParams(method="pooled", q=0.995), trim=None)
    voted = agree_threshold(st, DetectParams(q=0.99), trim=None)
    assert pooled == pooled_quantile(st, 0.995)
    assert voted == pytest.approx(np.mean([s["q"]["0.99"] for s in st]))


def test_trimming_sites_stops_one_doctored_histogram_from_moving_the_pooled_threshold():
    honest = [stats_of(e) for e in sites(3)]
    liar = stats_of(np.full(3000, 5000.0))                      # one site reports every error at the top of the range
    clean = pooled_quantile(honest, 0.995)
    assert pooled_quantile(honest + [liar], 0.995) > 10 * clean            # untrimmed: dragged far up
    assert abs(pooled_quantile(honest + [liar], 0.995, trim_sites=1) - clean) / clean < 0.5    # trimmed: the liar and one honest site go
    assert pooled_quantile(honest, 0.995, trim_sites=99) > 0               # trimming never empties the set


def test_a_site_without_a_histogram_is_an_error_not_a_silent_fallback():
    st = [stats_of(e) for e in sites(2)]
    del st[0]["hist"]
    with pytest.raises(ValueError, match="histogram"):
        pooled_quantile(st, 0.99)


def test_client_error_stats_reports_a_histogram_that_counts_every_row():
    m = Autoencoder()
    load_flat(m, initial_weights(0))
    m.eval()
    x = np.random.default_rng(0).normal(size=(300, 115)).astype(np.float32)
    s = client_error_stats(m, Scale(np.zeros(115, np.float32), np.ones(115, np.float32)), x)
    assert sum(s["hist"]) == 300 == s["n"]
