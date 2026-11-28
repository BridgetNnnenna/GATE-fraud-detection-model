# GATE Milestone 8 — Matched Elliptic Ablation and Timing Audit
**Date:** October 22, 2026  
**Stage:** Exploratory, independent research reproduction — NOT a peer-reviewed validation or the complete GATE model.

## Executive result
We independently reran 40-iteration gradient-boosting ablations on the Elliptic Bitcoin graph. The 165-feature baseline achieved average precision (AP) of **0.539517** on the held-out temporal test period. Adding six basic end-of-snapshot graph features reached **0.539950** (increase of **0.000432**); adding the previously cached Louvain-based SDAS adaptation alone resulted in **0.539517** (no change). This is NOT compelling evidence of a useful improvement. A time-step block bootstrap over the 8 test steps gave an exploratory 95% percentile interval of **[-0.000134, 0.001262]** for graph-minus-baseline AP. This includes zero. With only eight blocks, the interval is unstable; it is neither a formal statistical significance test nor a guarantee of generalization.

## Dataset and protocol
- **Data:** Elliptic Bitcoin transaction graph (`archive.zip`), real observations of Bitcoin transaction activity; **not bank account data or confirmed SAR outcomes**. No dataset redistributed with this package.
- **Label:** 1 = illicit-attributed, 2 = licit-attributed; unknown labels excluded from supervised evaluation. This introduces labeling/selection limitations.
- **Graph:** 203,769 transaction nodes and 234,355 directed edges, 49 numbered time steps.
- **Labeled chronological split:** Steps 1–34 train (29,894 labels), 35–41 validation (7,829), 42–49 test (8,841 with 408 illicit-labeled).
- **Metric:** scikit-learn `average_precision_score` (AP) on held-out test data. AP is often loosely referred to as PR-AUC but does not equal trapezoidal integration of the plotted PR curve.
- **Model in matched ablation:** `HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15, l2_regularization=1, random_state=42)` with float32 inputs, native missing value handling. Same split and hyperparameters for each tested feature configuration.
- **Original features:** Elliptic's first 93 anonymized features treated as local; remaining 72 are already graph-derived neighborhood aggregate features. **The 165-feature baseline is NOT graph-free.**
- **Added graph features:** Cached `in_degree`, `out_degree`, `degree`, `component_size`, `component_density`, `clustering`, generated in an earlier exploratory end-of-step experiment.
- **Added SDAS:** Cached `sdas_louvain` derived from a step-local Louvain community approximation. This is **not an exact reconstruction of the original GATE V1 SDAS** and not a trained GNN.

## Matched results
| Configuration | Number of features | Held-out test AP | Held-out test ROC-AUC |
|---|---:|---:|---:|
| All supplied Elliptic features | 165 | 0.539517 | 0.857858 |
| Supplied + basic graph | 171 | 0.539950 | 0.858485 |
| Supplied + SDAS approximation | 166 | 0.539517 | 0.857858 |
| Supplied + graph + SDAS | 172 | 0.539950 | 0.858485 |
| Local-only | 93 | 0.526786 | 0.825580 |
| Local + graph | 99 | 0.518578 | 0.826036 |
| Local + SDAS | 94 | 0.526032 | 0.825027 |

**Paired retrospective workload diagnostic:** For the globally top-ranked 2% (177) of held-out labeled transactions, baseline and baseline+graph each captured 172 of 408 illicit labels; precision about 97.18%, recall about 42.16%. This is a *retrospective global ranking diagnostic*, **not** a deployable real-time threshold (and omits the unknown-labeled population).

## Major temporal data finding
An independent join of all 234,355 edges to time-step assignments found:
- Same-step edges: **234,355 (100%)**.
- Edges joining nodes at different time steps: **0 (0%)**.
- Unknown endpoints: **0**.

Thus the public edge list does not provide cross-step network connections. The original graph and SDAS feature caches contain same-snapshot information and **cannot establish what was known at the arrival time of any individual transaction**. This dataset supports **end-of-step retrospective** graph analysis, but not conclusive real-time (pre-execution) alerting or interdiction research. Transaction ordering within a step is not established by these CSVs.

## Reconciliation with earlier GATE benchmark
Earlier archived exploratory benchmark reported AP **0.535640** for a 165-feature model. Inspection of its source showed it used **120 boosting iterations, default leaf settings, and median imputation**; the independent initial 2026-10-22 check used **40 iterations, 15 leaves, and native NaN handling**. These were therefore not matched models.

In a fresh repeat of 120-iteration median-imputed runs, AP was **0.554785 with float64 input**, versus **0.564053 with float32 input**. Neither exactly reproduces the archived **0.535640**. **Exact historical reproducibility remains unresolved**; dtype sensitivity, older runtime/library differences, file-processing details, or intermediate data transformations require audit. Do not compare these uncontrolled runs as evidence of method superiority. All matched ablation results above use the same 40-iteration protocol and float32 precision.

## What this means for our research
1. **Adekunle Fagbenro's critique remains valid.** We lack a reliable incremental graph/SDAS performance benefit, and full GATE's ensemble has yet to be evaluated in this matched real-data setup.
2. **Homsuk Liberty Dama's proposal remains an extension.** The Elliptic snapshots cannot validate transaction-arrival detection, pauses, or prevention. We need an event-level timestamped benchmark and later controlled institutional collaboration for that claim.
3. **Full GATE is not evaluated here.** No trained GNN or LSTM is being claimed. Prior White Paper and original GitHub ZIP are untouched.
4. **Unlabeled data matters.** Reported test precision/recall is only among transactions classified as known licit/illicit. It cannot be interpreted as bank-wide alert workload.
5. **Research contribution may be methodological.** A defensible paper can address temporality, leakage, feature availability and generalization even without a new top PR-AUC, provided claims follow experimental evidence.

## Next experiment recommendation
**Milestone 9A:** Prepare a fully isolated, reproducible Elliptic **end-of-snapshot** benchmark with frozen protocol, explicit feature provenance, multiple strong baselines and full original ensemble reimplementation, validation-only model selection, and several seeds / time-window stress tests. Make a clear distinction between using 93 local attributes versus 165 local+aggregate attributes. Produce a no-future-data graph construction audit.

**Milestone 9B:** Evaluate a dataset with timestamped event streams for the *early-warning* extension, separate from Elliptic's retrospective classification. Elliptic2 may broaden real blockchain **subgraph** generalization but does not itself prove bank-level or real-time performance. Validate its timestamps and task protocol before choosing the intervention study.

**Milestone 9C:** Seek approved institutional partnership for real regulated bank/payment data with lawful access, data governance, investigator assessment and clearly defined proxy outcomes. Do not call Bitcoin labels confirmed money laundering or SAR determinations.

## Included reproducibility files
- `reconcile_and_ablate.py`: loads user's own Elliptic `archive.zip`, prior cached graph features, and prior cached SDAS features; performs matched ablations.
- `precision_check.py`: runs two 120-iteration numeric-precision comparisons on original 165 features.
- `paired_uncertainty.py`: computes paired time-block bootstrap intervals and retrospective top-k ranking diagnostics.
- `matched_results.csv`, `methods.json`, `paired_uncertainty.json`, `edge_temporality_audit.json`: direct program outputs.
- `graph_features.pkl`, `GATE_Elliptic_SDAS_Original/sdas_louvain_features.pkl`: **previously generated feature caches** included so the matched code can run with only the original raw `archive.zip`; they are not new causal features.

### Reproduce (provided data archive separately)
1. Extract this ZIP adjacent to `archive.zip` so it sits at `.../GATE_M8_Reconciliation_Work/` and `archive.zip` is one directory above.
2. Install Python, NumPy, pandas, scikit-learn, and optionally NetworkX (used during earlier cached feature generation).
3. Run `python GATE_M8_Reconciliation_Work/reconcile_and_ablate.py`.
4. Run `python GATE_M8_Reconciliation_Work/paired_uncertainty.py`.
5. Run `python GATE_M8_Reconciliation_Work/precision_check.py`.

Source repository, user paper and underlying original data are unchanged. **The outputs document exploratory experiments only; no peer-reviewed, real-time, institutional deployment, or verified financial-loss reduction claims are supported.**
