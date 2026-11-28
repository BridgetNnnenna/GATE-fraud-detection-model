# Version 2.0 research summary

The authoritative study is the final independent working paper dated **November 12, 2026**, SSRN abstract 7078198. [Full accessible manuscript](docs/GATE_Version_2_0_Manuscript_TEXT.md).

## Key corrections relative to the original prototype

- Original synthetic test holdout: 7,500 transactions; 139 positives = 1.853% positive prevalence, different from the 1.2% prevalence of the full generated dataset.
- Original model AP 0.8126; simpler Gradient Boosting comparator 0.8241. More complex did not outperform on AP.
- Original full-graph feature calculations occurred before chronological split; original optimal threshold was selected using test data.
- V2 real benchmark tests use Elliptic and Elliptic2; these are different prediction units and distinct experiments.
- V2 matched three-seed Elliptic LightGBM average precision: local only 0.5282; four graph features only 0.0564; local + graph 0.5284.
- These experiments found no reliable extra predictive advantage from the tested graph descriptors.
- Restricted original Shapley examples were not independent explanation validation; no case-based analyst usability study was conducted.
- The numeric masking stress test demonstrates model sensitivity, not a validated adversarial defense.
- No institutional deployments, bank-specific SAR outcomes, cost reductions, or real-time effectiveness have been established.

## Future research priorities

(1) Register and independently implement fresh chronological comparisons; (2) test context-grounded investigator explanations; (3) assess robustness and drift; (4) seek authorized institutional or sandbox validation; (5) publish transparent negative and positive results.

This README and extracted manuscript copy document the updated findings. A separate prepared ZIP contains further experimental source files, data lineage and results which have not yet been fully integrated with GitHub.
