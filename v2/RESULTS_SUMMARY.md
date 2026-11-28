# GATE 2.0 — reported findings and limits

Source: Final working paper, November 12, 2026; see `../docs/GATE_Version_2_0_Manuscript_2026-11-12.pdf`.

| Dataset/experiment | Result | What it establishes |
|---|---|---|
| V1 synthetic (7,500 held-out transactions; 139 positives) | GATE AP **0.8126**, gradient boosting AP **0.8241** | GATE did not outperform the simpler baseline on AP; V1 threshold chosen on test labels and full-graph feature timing flawed. |
| Elliptic, matched 3-seed LightGBM | 93 local AP **0.5282**; four graph AP **0.0564**; combined AP **0.5284** | No consistent practical graph-feature gain in this comparison. |
| Elliptic directed GNN controlled comparator | GNN mean AP **0.3326**, no-edge comparator **0.4173** | Edge messages did not improve this matched GNN comparator. |
| Elliptic2 structural controls | Near low positive-label prevalence | Preliminary and not equivalent to Elliptic transaction labeling. |
| Feature masking | Combined AP declines from ~**0.5284** to **0.1704** in a controlled numerical probe | Sensitivity under an oracle-informed feature masking condition; not proof of realistic adversarial resilience. |

**Reporting standard:** All results are retrospective/exploratory. No production usage, independently demonstrated performance advantage, live detection, actual banking SAR outcomes, or realized compliance savings.
