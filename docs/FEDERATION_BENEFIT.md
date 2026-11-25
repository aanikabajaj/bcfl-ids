# Does federated learning help? A controlled test

Problem: the 24-hour soak showed live federated rounds (a model retrained on its own traffic) did nothing useful and, ungated, did harm. This page tests the thing federation is for here: **many sites, each with very little data of its own**.

**Short answer.** It depends on whether the site has data of its own, and on how different the sites are.

- A site with **no usable data** (a new site) gains a lot from a federated model when sites differ from each other: AUC +0.08 to +0.09.
- A site with **its own few minutes** gains only +0.008 AUC when sites are alike, and does **no better, or worse,** than training alone when sites differ.
- In every case the voted threshold gives far fewer false positives than a threshold from a few minutes of local data, at the cost of detection.

Earlier versions of this page reported other numbers (+0.02 to +0.06, then +0.005 to +0.009). Both were from a setup where the sites were nearly identical and the baseline was a model borrowed from another site. This page replaces them.

## Setting

One device type (camera, baby monitor, and so on) is installed at 9 sites. Each site records **3 minutes** of its own normal traffic. In the lab, normal use differs by a slow random "busyness" pattern at every site. Sites can also differ in **how many packets** the device sends and **how large** they are, by a log-normal factor per site (`--het`):

| Variation | Packet-rate factor (typical range) | Packet-size factor (typical range) |
|---|---|---|
| 0: same installation, only busyness differs | 1 | 1 |
| 1 | 0.5x to 2x | 0.67x to 1.5x |
| 2 | 0.25x to 4x (clipped 0.2x to 5x) | 0.45x to 2.2x (clipped 0.3x to 3x) |

These factors are my construction; real differences between homes are not known.

| Model | What it is | Traffic leaves the site? |
|---|---|---|
| Local | trained only on one site's few minutes | no |
| Federated | FedAvg of the sites' models, 20 rounds, only weights shared, threshold from the voted per-site statistics | no |
| Federated + fine-tuned | the federated model, then 1 or 5 epochs of training on the site's own rows | no |
| Pooled | one model trained on all sites' traffic together (upper bound) | yes |

Two tests, both over 5 device types x 6 repeats = 30 records per cell (`experiments_ae/fed_benefit.py`, summary with intervals by `experiments_ae/fed_benefit_report.py`):

1. **Unseen site** (`het0` to `het2` runs, and `fb2` for the earlier setting): the models are tested on a new site they never saw. "Local" is a model trained at another site. This is what a site with no data of its own would get.
2. **Own site** (`own0t` to `own2t`): each site is tested on its own later traffic (same rate and size factors, new busyness). "Local" is trained on that site's own 3 minutes. This is the fair baseline for a site that takes part.

A site needs at least 200 normal rows to train anything; smaller sites (about 1 of 9, all from the bursty device 7) are left out and counted. "Detection at 1% false positives" sets each model's threshold from the test traffic's own normal errors, so it isolates model quality from calibration. Detection and false positives use the shipped vote (2 s window, at least 20 rows). No training run diverged.

## Result 1: a site with no data of its own (AUC; difference from local with 95% interval)

| Variation | Local (another site's model) | Federated | Pooled |
|---|---|---|---|
| 0 | 0.972 | 0.981 (+0.009, CI +0.005 to +0.013) | 0.987 |
| 1 | 0.861 | 0.940 (+0.079, CI +0.037 to +0.129) | 0.962 |
| 2 | 0.805 | 0.894 (+0.090, CI +0.043 to +0.138) | 0.943 |

When sites are alike, borrowing another site's model is almost as good. When they differ, a model from one site is poor at another (false positives 85% to 89% at variation 1 and 2) and the federated model is much better, though pooled traffic is better still (it is 0.022 to 0.049 AUC above federated). With only 3 sites federated was not reliably better than local (the intervals include zero).

## Result 2: a site with its own few minutes (AUC)

| Variation | Local (its own 3 min) | Federated | Federated + 5 epochs on own rows | Pooled |
|---|---|---|---|---|
| 0 | 0.966 | 0.975 (+0.008, CI +0.002 to +0.015) | 0.974 (+0.007) | 0.985 (+0.018) |
| 1 | 0.951 | 0.938 (-0.013, CI -0.037 to +0.005) | 0.950 (-0.001) | 0.950 (-0.001) |
| 2 | 0.941 | 0.897 (-0.044, CI -0.085 to -0.016) | 0.930 (-0.011, CI -0.023 to +0.001) | 0.928 (-0.013) |

Detection at 1% false positives, federated minus local: +0.033 at variation 0 (CI -0.005 to +0.084), -0.067 at 1 (CI -0.112 to -0.025), -0.152 at 2 (CI -0.231 to -0.084). So **for a site that has its own data and sites that differ, the federated model is a worse model than the site's own.** Fine-tuning on the site's own rows recovers most of the gap but does not beat training alone.

## Result 3: the threshold

Whatever the test, the threshold a site gets from a few minutes of its own data is badly calibrated: false positives 42% to 47% for local models at their own site, 85% to 89% for another site's model. The federated threshold (a trimmed vote of per-site quantiles) gives 9% to 12% at the own-site test. It also costs detection with the shipped vote: 95% down to 89% at variation 0, 95% down to 80% at 1, and 93% down to 66% at 2. Pooled models have good detection but 37% to 50% false positives. In an earlier smaller test, recalibrating the federated threshold on the new site's own 3 minutes raised false positives from 2.6% to 17.5%.

## What this means

1. **Federation earns its place as a cold start.** A site with no usable data of its own gets a much better model from the federation when sites differ (+0.08 to +0.09 AUC), without any traffic leaving other sites.
2. **A site that has data should not just take the federated model.** With 3 minutes of its own traffic it does as well or better alone on model quality when sites differ. Taking the federated model and training a little on its own traffic gets close (within 0.001 to 0.011 AUC) but not better.
3. **The voted threshold is the practical gain.** It is what keeps false positives usable (10% against 45%), and it is not specific to federated models: a conservative threshold from several sites could be paired with a site's own model. That combination was not tested.
4. **Pooling traffic would be better than averaging weights** (+0.01 to +0.05 AUC), but it gives up the privacy reason for federating.

## Caveats

- The lab is simulated. Sites differ only in busyness and in packet rate and size factors that I chose. Real sites differ in more ways, in either direction.
- 3 minutes of data per site only (an earlier run with 10 minutes at variation 0 gave the same pattern with smaller gains, AUC +0.005). The own-site test uses the first three trainable sites per record.
- False positives are high for every model on these tests because each model saw only 3 minutes of normal traffic. The numbers compare models; they are not what a deployed system would show.
- This is offline, multi-site training. It does not change the finding that live self-training on a site's own stream is harmful unless gated (`docs/FIXES_AFTER_SOAK.md`).
- Still not shown: a gain from federation under drift in a single site, or anything on real devices.

## What to do with it

- Use federation to give new or data-poor sites a starting model and a calibrated threshold.
- Once a site has enough of its own normal traffic, let it train or fine-tune locally and compare against the federated model before replacing it.
- Do not retrain a site's model on its own live stream without the safeguards in `docs/FIXES_AFTER_SOAK.md`.

## Reproduce

```
python -m experiments_ae.fed_benefit --devices 4 --minutes 3 --repeats 6 --het 2 --name het2_4              # unseen site, one device type
python -m experiments_ae.fed_benefit --own-site --devices 4 --minutes 3 --sites 9 --repeats 6 --het 2 --name own2t_4   # own-site test
python -m experiments_ae.fed_benefit_report --prefix own2t_                                                   # table with intervals
```

Result files: `artifacts/results_lab/` (`fb2_*` unseen site, same installation, 3 and 10 minutes; `het1_*`, `het2_*` unseen site, varied; `own0t_*`, `own1t_*`, `own2t_*` own site).
