# Which threshold rule should a federation ship?

Problem: most of the false-positive gain from federation came from the voted threshold, not from a better model (`docs/FEDERATION_BENEFIT.md`). The coordinator's rule was never compared with alternatives. This page does that, on a fixed federated model, so only the threshold changes.

## Setting

The same as the federation test: one device type at 9 sites, 3 minutes of normal traffic each, FedAvg model, at three levels of difference between sites (variation 0, 1, 2). Each site keeps some of its normal rows aside; the rules turn those rows' errors into one threshold. Each rule is then tested (1) on a **new site** the model never saw and (2) on each site's **own later traffic**. 5 device types x 6 repeats per variation level (29 to 30 records each), `experiments_ae/threshold_rules.py`, results in `artifacts/results_lab/thr*_*.json`.

| Rule | How the threshold is set |
|---|---|
| voted | the coordinator's rule so far: mean of the sites' 99th percentiles |
| median_q99, max_q99 | median, or largest, of the sites' 99th percentiles |
| pooled_q99, pooled_q995, pooled_q999 | the 99th, 99.5th, 99.9th percentile of all sites' errors together |
| voted_x1.5, voted_x2 | the voted threshold times 1.5 or 2 |
| own_q99 | the 99th percentile of the tested site's own few minutes under the federated model |

(`mean_q99` gave the same numbers as `voted`: the coordinator does not trim with the settings used here.)

## Results on a new site (detection of attack rows / false-positive rate: mean, median, 90th percentile / share of records with false positives of 5% or less)

| Variation | Rule | Detection | False positives | Within 5% |
|---|---|---|---|---|
| 0 | voted | 0.90 | 8.2% (3.7%, 20.9%) | 55% |
| 0 | **pooled_q995** | **0.90** | **3.8% (2.3%, 8.5%)** | **76%** |
| 0 | voted_x1.5 | 0.89 | 4.8% (2.6%, 15.5%) | 72% |
| 0 | voted_x2 | 0.88 | 2.7% (1.3%, 6.2%) | 86% |
| 0 | pooled_q999 | 0.85 | 0.4% (0.0%, 0.8%) | 100% |
| 0 | own_q99 | 0.89 | 16.8% (3.0%, 56.7%) | 55% |
| 1 | voted | 0.87 | 14.6% (1.9%, 49.6%) | 67% |
| 1 | **pooled_q995** | **0.84** | **10.0% (1.3%, 21.4%)** | **77%** |
| 1 | voted_x1.5 | 0.81 | 8.3% (1.1%, 14.4%) | 80% |
| 1 | voted_x2 | 0.78 | 5.7% (0.6%, 9.7%) | 80% |
| 1 | pooled_q999 | 0.70 | 3.7% (0.2%, 2.6%) | 93% |
| 1 | max_q99 | 0.71 | 5.7% (0.2%, 5.7%) | 90% |
| 2 | voted | 0.77 | 10.5% (1.4%, 23.3%) | 73% |
| 2 | **pooled_q995** | **0.70** | **6.3% (1.2%, 17.3%)** | **80%** |
| 2 | voted_x1.5 | 0.62 | 5.4% (0.7%, 10.3%) | 80% |
| 2 | voted_x2 | 0.55 | 2.2% (0.3%, 5.3%) | 90% |
| 2 | pooled_q999 | 0.41 | 3.8% (0.2%, 1.8%) | 93% |
| 2 | max_q99 | 0.39 | 1.9% (0.1%, 3.7%) | 90% |

Paired against `voted`, the pooled 99.5th percentile lowers false positives by 2 to 5 points in every cell (intervals exclude zero except the own-site test at variation 0), and gives up little detection when sites are alike: -0.009 (CI -0.029 to +0.007) on a new site, -0.006 (CI -0.014 to +0.001) on a site's own traffic at variation 0. When sites differ it gives up more: -0.035 at variation 1 and -0.075 at variation 2 on a new site. At comparable false-positive levels it keeps more detection than simply scaling the voted threshold (variation 2: 0.70 at 6.3% false positives against 0.62 at 5.4% for x1.5). The own-site test shows the same pattern (false positives 7.7% to 5.0%, 8.7% to 6.5%, 12.1% to 7.2% from variation 0 to 2).

## What this shows

1. **The pooled 99.5th percentile is the best all-round rule here, and it should replace the voted mean.** It lowers false positives and keeps more detection than the alternatives at similar false-positive levels, and it is more stable from site to site than the voted mean or the median.
2. **Rules move along one curve.** A higher threshold trades detection for fewer false positives, and some rules do it more efficiently than others. If the false-alert budget is tight, a higher pooled quantile (99.9%) brings false positives near zero but costs 5 points of detection when sites are alike and 17 to 36 points when they differ.
3. **No rule fixes the tail.** Even with the best rule, 20% to 24% of records have false positives above 5%, and the 90th percentile is 9% to 21% at variation 1 and 2. A new site that behaves unlike the others is flagged heavily whatever the threshold. That is a model problem, not a threshold one.
4. **A site's own few minutes make a poor threshold** (`own_q99`: false positives up to 17% on average, 57% at the 90th percentile), as found earlier.

## What was implemented

- `DetectParams(method="pooled", q=0.995)` in `bcfl_ae/detect.py`. Each site reports, with its other error statistics, a histogram of its held-back normal errors (1000 log-spaced bins); the coordinator adds the histograms and reads the pooled quantile (within the 2.3% bin width of the exact value, checked in `tests/test_threshold_rules.py`). No row leaves a site.
- `python -m live.lab_run ... --federate --threshold-rule pooled --threshold-q 0.995`. The default is still `voted`, so earlier commands and results are unchanged; the recommendation is to use `pooled`.
- A site that does not send a histogram is an error for the pooled rule, not a silent fallback.

## A dishonest site (`experiments_ae/threshold_poison.py`, `tp1_a.json`, 19 records, variation 1)

k of 9 sites report doctored error statistics. Detection / false positives on a new site, clean reference: voted 0.87 / 9.0%, pooled 0.82 / 4.5%.

| Doctoring | Rule | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| every error x10 (threshold up) | voted | 0.77 / 2.8% | 0.59 / 1.1% | 0.49 / 0.5% |
| | pooled | 0.66 / 0.9% | 0.48 / 0.3% | 0.34 / 0.2% |
| | pooled, trim 1 site per end | **0.82 / 4.0%** | 0.67 / 0.8% | 0.47 / 0.3% |
| | pooled, trim 2 | 0.82 / 4.3% | **0.82 / 2.4%** | 0.65 / 0.7% |
| every error x0.1 (threshold down) | pooled / trim 1 | 0.83 / 5.7% | 0.83 / 6.0% | 0.88 / 7.4% (trim 1: 16.7%) |
| all errors reported at the top of the range | voted, pooled | detection 0.00 | 0.00 | 0.00 |
| | pooled, trim 1 | **0.81 / 4.5%** | 0.00 | 0.00 |
| | pooled, trim 2 | 0.81 / 4.3% | **0.75 / 2.3%** | 0.00 |

- Both the voted mean and the pooled rule are open to one lying site. An untrimmed pooled threshold is moved as easily as the mean (one site at the top of the range gives detection 0).
- Dropping the lowest and highest sites before pooling (`--threshold-trim-sites 1`) neutralises one liar at almost no cost (clean run 0.83 / 4.9% against 0.82 / 4.5%). It handles at most as many liars as it trims from each end.
- **The coordinator's guard band (0.5x to 2x of the validated threshold) is the backstop**: with it, even the extreme doctoring left detection 0.77 and false positives 2.1%, whatever the rule. It only bounds the damage; it does not remove it.
- Recommendation: ship `--threshold-rule pooled --threshold-q 0.995 --threshold-trim-sites 1` and keep the guard band.
- Not tested: a liar who reports a believable but slightly shifted histogram; the check is of crude doctoring.

## Caveats

- The lab is simulated and the variation is mine. Simulated sites differ in rate and size only.
- The pooled rule has no trimming: a lying site could shift it by reporting a doctored histogram. The old rule had the same exposure (a mean) unless the trimmed vote was on. The trusted-data check and the guard band (half to twice the first threshold) still apply, but the pooled rule has not been tested against a poisoned site.
- Detection and false positives here use the shipped 2 s vote; the rankings of the rules may differ with another vote.
- Still the same limits as before: three minutes of data per site, no real devices.
