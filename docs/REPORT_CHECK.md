# Dissertation-I report checked against this folder

Checked on 26 November 2026 against the report PDF ("Updated final"), the saved results in `artifacts/results/` and the code. Page numbers are the numbers printed on the report's pages. Nothing in the PDF was changed.

## 1. Settle first: parts of the report that this folder cannot back

**Update, 27 November 2026:** the IPFS, fog and re-check code was found on the GitHub branch `feature/verifiable-audit` and merged on the local branch `fog-ipfs`, with the four scripts of Appendix A and their saved results. The table below describes the folder before that merge. The report's numbers in these sections have not yet been compared with the merged results.

No file here (nor in `C:\Dev\bcfl-soak`) contains any IPFS or fog code. The report's own screenshots (Figures 10.5 to 10.7) show a "Fog and IPFS" tab and a "Server lies on the chain" option, so a version with these features appears to exist somewhere else, probably the team's GitHub repository. **Get that version and check it before relying on this section.**

| Report | What is missing or different here |
|---|---|
| IPFS update store (abstract, objective 6, 9.9, Table 9.4) | No code |
| Fog nodes and their results (9.9, 10.8, Tables 10.9 and 10.10) | No code, no saved results; no run in `grid.jsonl` has a fog setting |
| Re-check from stored files, and the lying-server demonstration (9.9, 10.9) | No code |
| Reliability and clock-value findings (10.11: calibration error, noise input, unseen families, clock feature) | No script and no saved results |
| Appendix A: `experiments.fog_eval`, `fog_crowded`, `reliability_check`, `timestamp_check` | These four scripts are absent |
| 22 API routes (5.3, 9.11) | 17 |
| Seven dashboard views (9.11) | Six (no "Fog and IPFS" view) |
| 188 Python tests (5.2, 5.3, 9.11) | Not reproducible here: the folder now has 303, including later work |
| 40 Python files, about 5,000 lines; 1,479 lines of front end (9.11) | Fewer in the corresponding folders here |
| Git and GitHub (5.3, 6.2, 13) | This folder has no remote; not checked |

Also not checked: the gas figure and the audit demonstrations in 10.9.

## 2. Errors to correct

1. **Section 10.1, the run count.** "444 runs: eleven attack settings against eight aggregation rules, with three seeds" gives 264. The other 180 are the runs that vary the number of attackers (1, 2 and 4 attackers x 10 attacks x 2 rules x 3 seeds). Suggested: "The experiments comprise 444 runs: a main grid of 264 (eleven attack settings, eight rules, three seeds) and 180 further runs that vary the number of attackers."
2. **Section 10.5.** "Three attacks are almost never caught" is followed by five. Suggested: "Five attacks are rarely or never caught".
3. **Table 10.2 and the text above it (pages 29-30).** The table is seed 1, and the families it shows as failing depend on the seed. UDP recall is 0.001 with seeds 1 and 2 but **0.999 with seed 3**; Mirai ack recall is 0.32, 0.29 and 0.71. Add: "Which of tcp and udp is named correctly varies between seeds."
4. **Table of contents and lists of tables and figures.** The page numbers are out of date from chapter 6 on (for example chapter 9 is listed on 17 and is on 19; chapter 10 on 26, is on 29; chapter 11 on 41, is on 44). Update the fields before exporting.
5. **Page 10 is blank** apart from its number.
6. **Declaration.** "has not been previously formed the basis" should be "has not previously formed the basis".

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

`docs/PAPER_RECONCILIATION.md` is an earlier list made without the PDF. It calls IPFS, fog nodes and the re-check "not implemented"; read that as "not in this folder" (section 1).
