"""Does federated learning actually help? A controlled test of the one thing it is for here: many sites, each with little data.

Setting. One device type (say, the camera) is installed at K sites. Normal use differs from site to site and hour to hour (in the lab,
a slow random "busyness" factor changes every two minutes and is different at every site). Each site records only a few minutes of its
own normal traffic. We compare, on the same unseen test stream (a new site, normal traffic plus attacks):

  local      a model trained only on one site's few minutes (what a site can do alone, no sharing)
  federated  the average of models trained at K sites, only weights shared, no traffic (FedAvg over 20 rounds)
  pooled     one model trained on all K sites' traffic together (the privacy-breaking upper bound)

Nothing here uses live federation inside the stream; it is the offline training question: does sharing weights between sites give a
better detector than each site training alone? Repeated with several random site sets. Writes artifacts/results_lab/fed_benefit.json.

Run: python -m experiments_ae.fed_benefit [--devices 4 5 6 7 8] [--minutes 3 10] [--sites 3 9] [--repeats 3]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from bcfl_ae.data import AEClient
from bcfl_ae.detect import DetectParams
from bcfl_ae.federated import ae_config, run_ae_simulation
from bcfl_ae.model import row_errors
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN
from bcfl_ids.data import signed_log
from experiments_ae.lab_ae import model_from
from live import lab
from live.extractor import FeatureExtractor
from live.scoring import timed_vote
from live.sources import EndlessSource, vary_batch

WARM = 60.0
MIN_ROWS = 200   # fewest normal rows a site needs in order to train anything


def features(pkts) -> np.ndarray:
    ex, out = FeatureExtractor(), []
    for i in range(0, len(pkts), 20000):
        out.append(signed_log(ex.process(pkts[i : i + 20000])).astype(np.float32))
    return np.concatenate(out) if out else np.empty((0, 115), np.float32)


def site_params(seed: int, het: float) -> tuple[float, float]:
    """How this installation differs from the lab's reference one: a packet-rate factor and a packet-size factor, log-normal around 1.
    `het` scales the spread: 0 = every site identical apart from its busyness pattern; 1 = rates mostly within 0.5x to 2x and sizes within
    0.67x to 1.5x; 2 = rates 0.25x to 4x and sizes 0.45x to 2.2x."""
    if het <= 0:
        return 1.0, 1.0
    r = np.random.default_rng(seed * 7 + 13)
    return float(np.clip(np.exp(r.normal(0, 0.7 * het)), 0.2, 5.0)), float(np.clip(np.exp(r.normal(0, 0.4 * het)), 0.3, 3.0))


def site_rows(device: int, seed: int, minutes: float, het: float = 0.0, param_seed: int | None = None) -> np.ndarray:
    b = lab.benign(device, seed, 0.0, WARM + minutes * 60.0)
    if het > 0:
        rate, size = site_params(seed if param_seed is None else param_seed, het)
        b = vary_batch(b, np.random.default_rng(seed + 77), rate, size)
    x = features(b.to_pkts())
    return x[b.t >= WARM]


def test_stream(device: int, seed: int, seconds: float = 2400.0, het: float = 0.0, param_seed: int | None = None):
    rate, size = site_params(seed if param_seed is None else param_seed, het)
    src = EndlessSource(device, seed, attack_prob=0.6, drift_at=0.0 if het > 0 else None, drift_gain=rate, drift_size=size)
    pk, y = src.pop(seconds)
    x = features(pk)
    t = np.fromiter((p.t for p in pk), dtype=np.float64, count=len(pk))
    keep = (t >= WARM) & (y >= 0)
    return x, y, t, keep


def client(device: int, x: np.ndarray, seed: int) -> AEClient:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    nv = max(50, int(0.15 * len(x)))
    return AEClient(device, x[idx[nv:]], np.empty((0, 115), np.float32), np.empty(0, np.int64), x[idx[:nv]][:5000], Path("."))


def train(clients: list[AEClient], seed: int):
    r = run_ae_simulation(clients, ae_config(defence="fedavg", rounds=20, seed=seed, lr=1e-3, local_epochs=1), DetectParams(q=0.99, window=80), eval_split=None)
    return model_from(r["weights"]), r["scale"], r["threshold"]


def score(model, scale, thr, test) -> dict:
    x, y, t, keep = test
    e = row_errors(model, scale.apply(x))
    if not np.isfinite(e).all():           # a training run that diverged: reported as such, not averaged in
        return {"diverged": True, "auc": float("nan"), "detection_at_1pct_oracle_fpr": float("nan"), "detection": float("nan"), "false_positive_rate": float("nan"), "raw_false_positive_rate": float("nan")}
    sm = timed_vote(t, e > thr, 80, 2.0, 20)
    ben, att = keep & (y == BENIGN), keep & (y > 0)
    # threshold-free quality: share of attack rows above the 99th percentile of this site's own normal errors (needs the test labels, so an oracle)
    oracle = float((e[att] > np.quantile(e[ben], 0.99)).mean())
    return {"auc": float(roc_auc_score(y[keep] > 0, e[keep])), "detection_at_1pct_oracle_fpr": oracle, "detection": float(sm[att].mean()), "false_positive_rate": float(sm[ben].mean()), "raw_false_positive_rate": float((e[ben] > thr).mean())}


def run_own_site(a) -> None:
    """The fairer baseline for a site that takes part: its own few minutes against the federated model, both tested on that same site
    (same rate and size factors as its training data, new busyness, later time). The main grid tests on a site the models never saw."""
    runs = []
    for d in a.devices:
        for rep in range(a.first_repeat, a.repeats):
            for m in a.minutes:
                rows = {s: site_rows(d, 100 * rep + s + 1, m, a.het) for s in range(max(a.sites))}
                size = {s: len(rows[s]) for s in rows}
                able = [s for s in sorted(rows) if size[s] >= MIN_ROWS]
                mine = able[:3]
                tests = {s: test_stream(d, 6000 + 100 * rep + s, het=a.het, param_seed=100 * rep + s + 1) for s in mine}
                rec = {"device": d, "repeat": rep, "minutes_per_site": m, "het": a.het, "mode": "own_site", "sites_too_small_to_train": len(rows) - len(able), "sites_tested": mine}
                loc = [score(*train([client(1, rows[s], rep)], rep), tests[s]) for s in mine]
                rec["local"] = {k: float(np.nanmean([r[k] for r in loc])) for k in loc[0] if k != "diverged"} if loc and not any(r.get("diverged") for r in loc) else None
                for K in a.sites:
                    use = [s for s in range(K) if size[s] >= MIN_ROWS]
                    cs = [client(i + 1, rows[s], rep + s) for i, s in enumerate(use)]
                    mdl, scl, thr = train(cs, rep)
                    # Personalisation: start from the federated model and train a little on the site's own rows. The threshold is either the
                    # federated one or this site's own 99th percentile on its few held-back minutes.
                    from bcfl_ae.federated import local_train
                    from bcfl_ae.model import Autoencoder
                    from bcfl_ids.model import to_flat
                    w0 = to_flat(mdl).clone()
                    for E in (1, 5):
                        tuned, tuned_cal = [], []
                        for s in (s for s in mine if s in use):
                            cl = client(1, rows[s], rep)
                            cfg = ae_config(defence="fedavg", rounds=1, seed=rep, lr=1e-3, local_epochs=E)
                            xtr = torch.from_numpy(scl.apply(cl.x_train))
                            delta = local_train(Autoencoder(), w0, xtr, cfg, torch.Generator().manual_seed(rep + s))
                            m1 = model_from(w0 + delta)
                            tuned.append(score(m1, scl, thr, tests[s]))
                            tuned_cal.append(score(m1, scl, float(np.quantile(row_errors(m1, scl.apply(cl.x_val_benign)), 0.99)), tests[s]))
                        for name, lst in ((f"federated_{K}_sites_tuned{E}", tuned), (f"federated_{K}_sites_tuned{E}_owncal", tuned_cal)):
                            rec[name] = {k: float(np.nanmean([r[k] for r in lst])) for k in lst[0] if k != "diverged"} if lst and not any(r.get("diverged") for r in lst) else None
                    fed = [score(mdl, scl, thr, tests[s]) for s in mine if s in use]
                    rec[f"federated_{K}_sites"] = {k: float(np.nanmean([r[k] for r in fed])) for k in fed[0] if k != "diverged"} if fed and not any(r.get("diverged") for r in fed) else None
                    if not a.no_pooled:
                        pm, ps, pt = train([client(1, np.concatenate([rows[s] for s in use]), rep)], rep)
                        pl = [score(pm, ps, pt, tests[s]) for s in mine if s in use]
                        rec[f"pooled_{K}_sites"] = {k: float(np.nanmean([r[k] for r in pl])) for k in pl[0] if k != "diverged"} if pl and not any(r.get("diverged") for r in pl) else None
                runs.append(rec)
                print(json.dumps({k: ({kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)} if isinstance(v, dict) else v) for k, v in rec.items()}), flush=True)
                (ARTIFACTS_DIR / "results_lab" / f"{a.name}.json").write_text(json.dumps({"runs": runs}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own-site", action="store_true", help="test each model on the same sites it was trained at, not on an unseen site")
    ap.add_argument("--devices", type=int, nargs="*", default=[4, 5, 6, 7, 8])
    ap.add_argument("--minutes", type=float, nargs="*", default=[3.0, 10.0])
    ap.add_argument("--sites", type=int, nargs="*", default=[3, 9])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-pooled", action="store_true")
    ap.add_argument("--name", default="fed_benefit")
    ap.add_argument("--first-repeat", type=int, default=0)
    ap.add_argument("--het", type=float, default=0.0, help="how different the sites are from each other (0 = only busyness differs; 1 and 2 add per-site packet rate and size factors)")
    ap.add_argument("--recal", action="store_true", help="also test: global model with the threshold recalibrated on the new site's own few minutes of normal traffic")
    a = ap.parse_args()
    if a.own_site:
        run_own_site(a)
        return
    runs = []
    t_all = time.time()
    for d in a.devices:
        for rep in range(a.first_repeat, a.repeats):
            test = test_stream(d, 5000 + rep, het=a.het)
            for m in a.minutes:
                rows = {s: site_rows(d, 100 * rep + s + 1, m, a.het) for s in range(max(a.sites))}
                size = {s: len(rows[s]) for s in rows}
                # A site needs MIN_ROWS normal rows to train anything. Bursty devices sometimes record far fewer in a few minutes (16 rows
                # against 16,000 for another site): such a site is left out of every model and counted, not silently averaged in as NaN.
                able = [s for s in sorted(rows) if size[s] >= MIN_ROWS]
                # local: sites alone; report the mean over the first few trainable sites so one lucky site does not decide
                loc = [score(*train([client(1, rows[s], rep)], rep), test) for s in able[:3]]
                rec = {"device": d, "repeat": rep, "minutes_per_site": m, "het": a.het, "site_factors": [list(site_params(100 * rep + s + 1, a.het)) for s in sorted(rows)], "test_site_factors": list(site_params(5000 + rep, a.het)), "site_rows": [size[s] for s in sorted(rows)], "sites_too_small_to_train": len(rows) - len(able)}
                rec["local"] = ({k: float(np.nanmean([r[k] for r in loc])) for k in loc[0] if k != "diverged"} if loc and not any(r.get("diverged") for r in loc) else None)
                for K in a.sites:
                    use = [s for s in range(K) if size[s] >= MIN_ROWS]
                    rec[f"trainable_sites_of_{K}"] = len(use)
                    if not use:
                        rec[f"federated_{K}_sites"] = None
                        continue
                    cs = [client(i + 1, rows[s], rep + s) for i, s in enumerate(use)]
                    mdl, scl, thr = train(cs, rep)
                    rec[f"federated_{K}_sites"] = score(mdl, scl, thr, test)
                    if a.recal:
                        cal = site_rows(d, 9000 + rep, m, a.het, param_seed=5000 + rep)      # the new (test) site's own normal traffic, same few minutes
                        rec[f"federated_{K}_sites_recalibrated"] = score(mdl, scl, float(np.quantile(row_errors(mdl, scl.apply(cal)), 0.99)), test)
                    if not a.no_pooled:
                        pooled = client(1, np.concatenate([rows[s] for s in use]), rep)
                        rec[f"pooled_{K}_sites"] = score(*train([pooled], rep), test)
                runs.append(rec)
                print(json.dumps({k: ({kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)} if isinstance(v, dict) else v) for k, v in rec.items()}), flush=True)
                (ARTIFACTS_DIR / "results_lab" / f"{a.name}.json").write_text(json.dumps({"runs": runs}, indent=1))
    print("done in", round(time.time() - t_all), "s")


if __name__ == "__main__":
    main()
