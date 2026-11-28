# GATE Version 2.0: Explainable Financial-Crime Screening Research

**Author:** Bridget Nnenna Chukwu | **Status:** independent exploratory research, November 12, 2026

GATE investigates whether engineered transaction, temporal and network indicators contribute useful, explainable evidence for financial-crime screening. **Version 2.0** is a critical empirical reassessment of the original synthetic GATE prototype and includes retrospective studies on public Elliptic and Elliptic2 Bitcoin benchmarks.

**Read the full [Version 2.0 manuscript text](docs/GATE_Version_2_0_Manuscript_TEXT.md)** and its [SSRN record](https://ssrn.com/abstract=7078198). The original Version 1.0 synthetic research and code are preserved under `src/`, `results/`, `figures/` and `docs/GATE_Model_White_Paper.pdf`.

## Selected reported results

| Evaluation | Average precision (AP) |
|---|---:|
| Original V1 synthetic GATE stack | 0.8126 |
| Original V1 synthetic Gradient Boosting comparator | 0.8241 |
| V2 Elliptic local-only LightGBM (93 attributes; three-seed mean) | 0.5282 |
| V2 Elliptic graph descriptors only (four features) | 0.0564 |
| V2 Elliptic combined local + graph features | 0.5284 |

The matched Elliptic results do **not** establish consistent meaningful gains from graph descriptors. Different V2 research studies test **distinct implementations**, not a single unchanged deployed GATE model.

## Critical methodological disclosures

- The original V1 experiment is **synthetic**; its model was not trained on institutional banking records.
- V1 engineered graph and temporal descriptors; it did **not** train an LSTM or GNN.
- The original V1 analysis involved full-graph feature computation before splitting over time and selected a threshold using test labels. Thus the earlier prospective-performance language requires qualification.
- Original Shapley attribution was restricted to selected features and sampled transactions. It was **not** independent validation of every alert or of investigators' ability to use explanations.
- V2 public Bitcoin benchmark work is retrospective and exploratory, including previously inspected test periods.
- No U.S. bank pilot, real-time deployment, verified SAR outcomes, reduction in false-alert workload, or operating-cost savings have been demonstrated.
- V2 code and source artifacts from distinct experiments need a dataset/provenance check for full independent reproduction.

## Repository organization

- `src/`, `data/`, `results/`, `figures/`: **Original V1 synthetic prototype**, retained for research traceability
- `docs/GATE_Model_White_Paper.pdf`: original historical V1 paper, not current scientific conclusion
- `docs/GATE_Version_2_0_Manuscript_TEXT.md`: text copy of the final November 12 V2 manuscript
- `V2_RESEARCH_SUMMARY.md`: updated research summary and next steps
- `CHANGELOG.md`: version history

The separately prepared **complete Version 2.0 ZIP** contains selected study scripts/results and the formatted PDF; those assets are not all incorporated into the current repository commit. Do not interpret this README change as a complete GitHub replication release.

## Research plans

Future work aims to improve chronological evaluation, matched baselines, investigator-oriented explanations and robustness; pursue independent replication; and, where appropriately authorized, evaluate institutional data. These are plans, not completed agreements.

## Citation

Chukwu, B. N. (2026). *GATE: A Graph-Augmented Temporal Ensemble for Explainable Financial-Crime Screening: Empirical reassessment using retrospective Bitcoin benchmarks and controlled graph ablations*. Independent working paper, Version 2.0. https://ssrn.com/abstract=7078198

## License

Original source code: MIT. External datasets are subject to their own applicable terms.
