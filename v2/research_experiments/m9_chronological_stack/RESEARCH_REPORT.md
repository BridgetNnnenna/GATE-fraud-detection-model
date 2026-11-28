# GATE Milestone 9 — Chronological GATE Learner-Stack Experiment on Elliptic
**Date:** 2026-11-03  
**Status:** Completed exploratory research experiment and diagnostics, **not** peer-reviewed or independent institutional AML validation.

## 1. Executive finding
We reproduced the Milestone 8 165-feature HistGradientBoosting test AP exactly (**0.539517**) when preserving the Elliptic input row order and model settings. We then evaluated an adaptation of GATE V1's original **learner stack** (Random Forest, Gradient Boosting, MLP; logistic regression meta-model) with chronological expanding-window out-of-fold predictions.

On 8,841 **known-labeled** held-out Bitcoin transactions (steps 42–49; 408 illicit-attributed), the stacked model obtained **AP 0.547392** using the original 165 supplied Elliptic variables. This compares with **0.539517** for the fixed HistGradientBoosting reference and **0.544998** for the stack's Random Forest component. A feature extension adding six cached graph statistics and an adapted Louvain-based SDAS proxy had **AP 0.544773**, which is **0.002620 LOWER** than the same stack without those seven extra columns.

**Neither a reliable ensemble advantage nor an incremental gain from our graph/SDAS adaptations has been established.** Preliminary paired time-step block intervals include zero. A larger weakness is **time-regime instability**: stack validation AP **0.925776** fell to test AP **0.547392**. When test step 42 is excluded in a post-hoc stress test, AP drops to **0.043553** (prevalence 2.53% in the remaining labeled test data). These differences require investigation before any claims about operational usefulness.

## 2. Data and protocol
- **Dataset:** real observed Bitcoin transaction network from Elliptic, not conventional bank records, confirmed cases of money laundering, or SAR investigation results. Raw dataset: `archive.zip`, supplied by researcher; redistributed nowhere in this package.
- **Total records:** 203,769 transaction nodes. Labels: class `1` = illicit-attributed, class `2` = licit-attributed; remaining transactions are unknown and **excluded** from training/test scoring (with nontrivial selection bias).
- **Known-labeled chronological split:** steps 1–34 train (29,894, with 3,462 illicit), 35–41 validation (7,829, with 675 illicit), 42–49 test (8,841, with 408 illicit).
- **Known-label illicit prevalence:** 11.58% train, 8.62% validation, 4.61% test. Only ~22–26% of all transactions are known-labeled per split.
- **Input baseline:** 165 anonymized Elliptic features, **including 72 neighborhood aggregate features**. The comparison is not graph-free.
- **Extension:** previously calculated end-of-snapshot `in_degree`, `out_degree`, `degree`, `component_size`, `component_density`, `clustering`, plus Louvain-based `sdas_louvain`; these are **NOT exact GATE V1 feature equivalents**, and may use connections formed later within the same transaction time step.
- **Model reference:** HGB with 40 iterations, 15 maximum leaves, L2=1 and fixed random seed 42 (as in matched M8).
- **Learner stack:** matching GATE V1's RF 150 trees/max depth 10/balanced; GB 100 trees/max depth 3/learning rate .1; MLP (32,16), up to 200 iterations/early stopping; balanced logistic regression meta-classifier. Median imputer/scaler trained only on permissible training windows.
- **Temporal-safe modification:** out-of-fold predictions from an **expanding-window** scheme (train through step 19 -> predict 20–24; train through 24 -> predict 25–29; train through 29 -> predict 30–34). The original repository's `StackingClassifier(cv=3)` is **not** reproduced verbatim because KFold can train on future steps when producing meta-features for older ones. Meta learner trained only on past out-of-fold rows; base models refit on all train steps 1–34; validation and test not used in training.
- **Metric:** `sklearn.metrics.average_precision_score` (AP), often called PR-AUC informally but distinct from numerical trapezoidal PR integration. ROC-AUC as secondary metric.
- **Critical:** This is an **end-of-snapshot retrospective benchmark**, not an event-arrival or pre-payment interception test.

## 3. Main matched test results

| Learner / configuration | Supplied Elliptic 165 AP | With graph+SDAS 172 AP | Supplied Elliptic 165 ROC-AUC | Graph+SDAS 172 ROC-AUC |
|---|---:|---:|---:|---:|
| HistGradientBoosting 40 | 0.539517 | 0.539950 | 0.857858 | 0.858485 |
| Random Forest | 0.544998 | 0.541956 | 0.863404 | 0.861117 |
| Gradient Boosting | 0.534272 | 0.534691 | 0.809751 | 0.810053 |
| MLP | 0.348422 | 0.400685 | 0.838411 | 0.837580 |
| **GATE-style temporal stack** | **0.547392** | **0.544773** | **0.860636** | **0.857591** |

Both configurations use exactly the same chronological split and model hyperparameters. No independent pre-registered external data replication or multi-seed stability has been established.

### Paired differences and exploratory uncertainty
Time-step block bootstrap (1,200 resamples of **only eight** held-out steps), approximate percentile intervals:

| Comparison | Observed AP difference | Exploratory 95% block interval |
|---|---:|---:|
| Stack 165 minus HGB 165 | +0.007875 | [-0.009884, +0.021722] |
| Stack 165 minus RF 165 | +0.002394 | [-0.000702, +0.006834] |
| Stack 172 minus Stack 165 | -0.002620 | [-0.007460, +0.001549] |

All intervals include zero. Block bootstrap with eight independent-or-partially-dependent steps can be unstable; these are exploratory diagnostics, **not formal evidence that effects are zero or significant**.

### Top 2% (retrospective labeled-only diagnostic)
Among the *known-labeled* 8,841 test transactions, top 177 scores included 172 illicit labels for HGB165, 175 for RF165, **177 for the stack165**, and 173 for stack172. **This extremely high labeled-only alert precision must not be described as bank-wide precision or operational yield:** unknown-labeled nodes were excluded from the denominator, and these are retrospectively ranked after complete time steps.

## 4. Time-regime stability and crucial negative finding
Validation AP for Stack165 was **0.925776**, while test AP was **0.547392**. Illicit prevalence falls from 8.62% to 4.61% among labeled transactions, but prevalence alone cannot be assumed to explain the entire drop.

The eight test steps are heterogeneous:

| Test time step | Known-labeled transactions | Illicit-attributed | Stack165 step AP |
|---:|---:|---:|---:|
| 42 | 2,154 | 239 | 0.893805 |
| 43 | 1,370 | 24 | 0.048376 |
| 44 | 1,591 | 24 | 0.071877 |
| 45 | 1,221 | 5 | 0.010101 |
| 46 | 712 | 2 | 0.256211 |
| 47 | 846 | 22 | 0.043673 |
| 48 | 471 | 36 | 0.179893 |
| 49 | 476 | 56 | 0.236965 |

A **post-hoc sensitivity check** excluding step 42 yields **Stack165 AP 0.043553** on 6,687 known-labeled transactions with 169 illicit labels (2.53% prevalence). In the same reduced test sample HGB165 AP is 0.039843, RF165 AP is 0.042018 and Stack172 AP is 0.042548. These analyses are exploratory and are not alternate pre-specified primary test scores. Step 42 accounts for 239/408 (58.6%) of all illicit-labeled records in the original test window.

**Implication:** The modest aggregate gain does not establish robust detection over changing financial-crime regimes. Performance heterogeneity and data/label shift should be principal methodological findings.

## 5. Scientific and practical interpretation
- **Adekunle Fagbenro's technical challenge:** Matched baselines and the exact original ensemble learner types are now studied on real blockchain activity, but the stack's AP improvement remains small, unstable and not statistically established. Distinctive value from SDAS/added graph features has **not** been demonstrated.
- **Homsuk Liberty Dama's early-warning proposal:** Still **not tested** here. Elliptic time steps do not provide sufficient order within the step for transaction-arrival scoring; snapshot graph information may contain future-within-step links. No stopping or preventing transactions is demonstrated.
- **Explainability:** This milestone does not independently test investigator utility or faithfulness of feature explanations.
- **Research distinction:** Elliptic's illicit-attributed nodes cannot be equated to formal money laundering convictions, SAR determinations, or institutional AML cases.
- **Technical distinction:** This is a GATE *learner-stack adaptation*, not an identical reproduction of original GATE V1 account history features and subgraph density asymmetry score. No trained GNN/LSTM is claimed.
- **Evidence discipline:** No published GATE paper, GitHub repository, or petition material was modified. No proven financial-loss savings, false-positive reduction on bank operations, or readiness for production is asserted.

## 6. Next research milestone recommended (M10)
1. **Freeze a truly new evaluation target.** Current test steps have been repeatedly studied. Design an independently pre-registered rolling-origin evaluation on new data or an external dataset; do not repeatedly optimize for steps 42–49.
2. **Study the time-regime shift.** Audit feature distributions, label provenance, and time-step-by-time-step AP and risk calibration; investigate why detection ability varies so sharply.
3. **Ablate actual GATE mechanisms, not proxies.** Determine which original graph/temporal/SDAS formulas are feasible and meaningful on the Elliptic transaction-node representation. Do not claim `sdas_louvain` is original SDAS.
4. **Evaluate Elliptic2 separately** as subgraph classification with its own task definitions, feature availability and leakage checks; do not pool incomparable scores.
5. **For true early-warning research:** identify or lawfully obtain timestamped event data and perform an event-arrival/pre-execution protocol, with clearly defined action authority and protected data governance. A timestamped *synthetic* banking benchmark can be used for method development but is not real banking validation.
6. **Independent expert review:** Ask AML/ML practitioners to critique the actual data/label assumptions and investigator-relevant operating points; share limitations alongside the strongest findings.

## 7. Artifacts and exact reproducibility
- `PROTOCOL.md` — frozen methodological description.
- `run_m9.py` — reproducible loader, matched training, chronological OOF stacking, metrics, predictions and test-step bootstrap.
- `analyze_m9.py` — post-hoc label prevalence, time-step stability, and paired uncertainty.
- `metrics.csv` — validation and test AP/ROC per model.
- `test_predictions.csv` — 8,841 held-out labeled transaction predictions to enable checking computations (transaction IDs retained from the research dataset; not raw banking identities).
- `topk_labeled_only.csv` — capacity diagnostic, not operational precision.
- `by_step_test.csv`, `split_label_prevalence.csv`, `posthoc_uncertainty.json`, `exploratory_block_bootstrap.json` — time step and uncertainty checks.
- `run_metadata.json` — tool versions, model settings, split metadata, input SHA-256 checksums and runtimes.
- `graph_features.pkl`, `sdas_louvain_features.pkl` — existing research-derived feature caches. Caution: pickle files must not be loaded from untrusted sources.

To reproduce: place user's `archive.zip` in the parent folder of this package, along with original repository ZIP, install `numpy`, `pandas`, `scikit-learn` and run `python run_m9.py`, followed by `python analyze_m9.py`. No dataset included in the package. For exact fidelity, use environment versions from `run_metadata.json`.
