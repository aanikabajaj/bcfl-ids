# Dissertation-I report checked against this folder

Checked on 26 and 27 November 2026 against the report PDF ("Updated final"), the saved results in `artifacts/results/` and the code. Page numbers are the numbers printed on the report's pages. Nothing in the PDF was changed.

## 1. The IPFS, fog and re-check sections are backed

An earlier version of this section said this folder could not back them. The code was then found on the team's GitHub branch `feature/verifiable-audit` and merged here. On 27 November 2026 the report was compared with that branch.

| Report | Result |
|---|---|
| Table 10.9 (fog against central gate) | Every figure matches `artifacts/results/fog_eval.json`; each fog node did hold exactly one attacker |
| Table 10.10 (attackers sharing a node) | Every figure matches `fog_crowded.json`; the caption is wrong (section 2, item 7) |
| 10.11 reliability and clock-value figures | Match `reliability.json` and `timestamp_check.json`, except one sentence (section 2, item 8) |
| 10.9 audit demonstrations | Rerun on the branch's code (seed 1): 110 transactions; 11,275,217 gas against 11,275,289 reported; honest re-check clean over 100 files; lying server passes the record check and fails the re-check with 40 problems, 3 differing decisions a round, a score of 90 on chain against 26 recomputed. The client named differs (2 here, 3 in the report); the report states no seed |
| Counts in 9.11 | On the branch: 188 Python tests collected, 17 contract tests, 22 API routes, 40 Python files with 5,004 lines, 1,479 lines of front end |
| Appendix A | The four fog and reliability scripts exist |

**The four experiments were re-run** on 27 November 2026, on the branch's code with the full dataset on this Windows computer. The saved results in `artifacts/results/` were left as they are.

| Re-run | Outcome |
|---|---|
| `fog_crowded` (Table 10.10) | All 179 numbers identical. This script fixes the thread count |
| `fog_eval` (Table 10.9) | Macro F1 moves by at most 0.015 and attackers rejected by about 2 points. The one honest rejection (0.28%, central, Fang) became 0%. The conclusions hold. The worst device's benign recall moves much more (central label flip 0.785 to 0.930): fog still has fewer false alarms there, by a smaller margin |
| `reliability_check`, deployed model (calibration, noise, explanation tests, planted truth) | Same figures, except planted truth 95.6% against 95.7% |
| `reliability_check`, retrained models | Unseen Mirai udpplain called benign 58.8% (reported 60.6%); of those, **67.5% at confidence 0.9 or more, where the report says "almost all"**. Held-out device benign recall 98.5% to 99.97% (reported from 98.0%). Per-record seed agreement 0.80 and 0.75 (0.77 and 0.73) |
| `timestamp_check` | Clock effects on the deployed model identical. Retraining: macro F1 0.666 as built, 0.675 clock fixed, 0.655 columns removed (0.663, 0.670, 0.653); still within noise of each other |

Retrained figures differ from run to run, most likely because these scripts do not fix the thread count, which the report already says changes results. For 10.11, soften "almost all at a confidence of 0.9 or more" to "most", or give it as one run's figure.

**The code has moved on since the report.** The report is right about the version it describes, but the current folder now also rejects a repeated round and client, anchors and re-checks the feature statistics, and has devices sign their updates in dashboard runs. So the limits stated in 9.8, 9.9 and 10.9, the transaction and gas figures, and the test counts no longer describe the current code. Say which version the report describes, or update it in Dissertation-II.

## 2. Errors to correct

1. **Section 10.1, the run count.** "444 runs: eleven attack settings against eight aggregation rules, with three seeds" gives 264. The other 180 are the runs that vary the number of attackers (1, 2 and 4 attackers x 10 attacks x 2 rules x 3 seeds). Suggested: "The experiments comprise 444 runs: a main grid of 264 (eleven attack settings, eight rules, three seeds) and 180 further runs that vary the number of attackers."
2. **Section 10.5.** "Three attacks are almost never caught" is followed by five. Suggested: "Five attacks are rarely or never caught".
3. **Table 10.2 and the text above it (pages 29-30).** The table is seed 1, and the families it shows as failing depend on the seed. UDP recall is 0.001 with seeds 1 and 2 but **0.999 with seed 3**; Mirai ack recall is 0.32, 0.29 and 0.71. Add: "Which of tcp and udp is named correctly varies between seeds."
4. **Table of contents and lists of tables and figures.** The page numbers are out of date from chapter 6 on (for example chapter 9 is listed on 17 and is on 19; chapter 10 on 26, is on 29; chapter 11 on 41, is on 44). Update the fields before exporting.
5. **Page 10 is blank** apart from its number.
6. **Declaration.** "has not been previously formed the basis" should be "has not previously formed the basis".
7. **Table 10.10 caption.** It says "one run per setting", but the figures are means of three seeds. Suggested: "(mean of 3 seeds)".
8. **Section 10.11, explanations of wrong verdicts.** "98.8% of the evidence is removed in both cases" is not what was saved: deleting the top ten features removes **91.9%** of the evidence for right verdicts and **98.8%** for wrong ones. Suggested: "(deleting the top ten features removes 91.9% of the evidence for right verdicts and 98.8% for wrong ones)". The point of the sentence still holds.

## 3. Smaller points

- Table 10.3: say the values are means of three seeds (seed 1 alone differs, for example Ennio Doorbell 99.68% against 99.44%).
- Table 9.2, "Scaling": in the code the attacker also trains on flipped labels, and the factor is 10.
- Section 10.4: "Multi-Krum is the weakest of the robust rules" holds for Min-Max and the adaptive attacker only; against sign flipping it beats the median (0.641 against 0.522).
- Acknowledgement says "Minor Project course"; the cover says Dissertation-I. Section 1.1 cites the Minor Project guidelines, so this may be intended.

## 4. What matches

Recomputed from `grid.jsonl` and identical: Tables 10.1, 10.5, 10.6, 10.7 and 10.8; the targeted-evasion shares; the adaptive attacker's figures; the 201 runs with the older size limit.

Also matching the saved files or code: Table 10.4 and the held-out-device range; the calibration ranges; the tuning result (0.721); the demonstration model's scores; the explanation results (10.10, Tables 10.11 and 10.12); the gate, score, reputation and trimming rules; the contract's behaviour and its 17 tests; the dataset and parameter counts.

## 5. Later work is not in this report

The report describes the supervised classifier. The benign-only autoencoder, the real-time lab and the drift, endpoint-check and slow-attacker results came later and appear nowhere in it, so none of its numbers needs changing because of them. They are material for Dissertation-II (`docs/DRIFT_ADAPTATION.md`, `docs/SLOW_ATTACKER.md`, `docs/RESULTS_AE.md`, `docs/RESULTS_LAB.md`).

`docs/PAPER_RECONCILIATION.md` is an earlier list made without the PDF. It calls IPFS, fog nodes and the re-check "not implemented"; they have since been merged (section 1).
