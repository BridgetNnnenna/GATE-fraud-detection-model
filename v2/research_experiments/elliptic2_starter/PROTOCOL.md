# GATE Milestone 11 — Elliptic2 subgraph validation, preregistration v1
**Date:** 2026-11-03  
**Status:** Data audit tooling written and smoke-tested on **artificial fixture only**. No Elliptic2 dataset obtained, no real-data classification results, and no GATE/Elliptic2 model fits. Original GATE paper, code, and petition unchanged.

## Research question
Does a GATE-inspired graph-aware, explainable subgraph classifier add *reliable incremental value* beyond simple and competitive graph baselines on Elliptic2, especially in the presence of dependence among examples and rarity of suspicious-labeled subgraphs?

## Source and target
The official **MITIBMxGraph/Elliptic2** repository cites Bellei et al., *The Shape of Money Laundering: Subgraph Representation Learning on the Blockchain with the Elliptic2 Dataset*. Five CSVs: `background_edges.csv`, `background_nodes.csv`, `connected_components.csv`, `edges.csv`, `nodes.csv`. The label is associated with a **subgraph of clustered Bitcoin addresses** (NOT individual Bitcoin transactions and NOT bank SAR determinations). Report exact label balance and provenance from files on ingestion.

Sources: https://github.com/MITIBMxGraph/Elliptic2 ; https://arxiv.org/abs/2404.19109 ; https://www.kaggle.com/datasets/ellipticco/elliptic2-data-set

## Locked design, before looking at Elliptic2 labels and predictions
1. **Data access / permissions.** Obtain Elliptic2 from the original source; respect dataset's CC BY-NC-ND 4.0 conditions, no redistribution in package. Full dataset may require more than 83 GB of working storage depending on extract and intermediate files. Record file sizes, checksum, software, RAM, CPU/GPU.
2. **Schema and dependency audit.** Run `audit_elliptic2.py` (provided). Compare labeled-component counts, official first-seen split proportions, repeated nodes within and across splits, and label prevalence. Check how the official preprocessing program assigns splits (first appearance of ccId in `nodes.csv`, modulo 10), rather than assuming randomization.
3. **Holdout protocol.** Primary: official first-seen split if verified, to enable comparison to official benchmarks. Record any cross-split cluster reuse. If overlap or ordering creates material dependence, use a separately predeclared grouped or provenance-aware split for a *secondary* sensitivity experiment; do not silently switch after inspecting test outcomes. Background graph may be transductive even when labeled subgraph memberships do not overlap.
4. **Labels.** Treat unknown/unlabeled labels separately; never assume unknown is licit. Record class proportions for train, validation, test. Confirm subgraph labels are attached to the correct ID and not inadvertently reused as numeric inputs.
5. **Baselines.** Start with a deliberately trivial subgraph size-only classifier (provided) to establish floor. Reproduce an official method such as GLASS or GNNSeg under the same splits and feature access. Add a competitive graph baseline (e.g., RevClassify) if resources allow. **Do not claim the trivial size-only comparator is competitive.** Reproduce official baselines before claiming GATE outperformance.
6. **GATE-inspired adaptation (future stage, not yet implemented).** Graph descriptors (fan-in/fan-out, path/cycle concentration where available), time-context variables only if valid timestamps exist, and an explainable stacking layer. Compare descriptor-only, graph model, and graph+context+GATE-style stack using matched split/data access and predeclared seeds. Do not relabel it a trained original GATE GNN, since the original GATE code uses engineered graph features with an RF/GB/MLP stack.
7. **Primary metric.** Scikit-learn Average Precision (AP) on labeled test subgraphs. Secondary ROC-AUC, PR curve, calibration metrics, stratified/top-1%-2%-5% rank results among *known-labeled* test subgraphs, compute cost and memory. AP is not equivalent to trapezoidal PR-AUC. Report prevalence beside AP; test confidence intervals should account for shared clusters when possible.
8. **Evaluation hygiene.** Train-only fitting and train-only feature normalization; hyperparameter/threshold decisions on validation only; test access only once for final estimates. Grouped evaluation if necessary. Avoid direct comparison with Elliptic1 AP because the prediction units and labels differ.
9. **Stability/causality.** No claim of real-time detection without suitable transaction arrival timestamps. No proof of laundering prevention, investigator time savings, or U.S. banking compliance value from Elliptic2 alone.
10. **Reporting and negative results.** Publish all component ablations, reasonable alternatives, uncertainty, and failures; distinguish method development from post-hoc diagnostics and independent external replication.

## Stop/go gates
- G1: all five official files plus enough storage and compute available; fail safely otherwise.
- G2: schema, unknown-label treatment, split manifest and overlap audit complete; resolve ambiguity before fitting.
- G3: official or strong reference benchmark replicated; freeze experiment configs.
- G4: train GATE-inspired extension under matched conditions and report unbiased comparison.

## What has been executed in this environment
- Located original Elliptic1 user archive and GATE repository, **not** Elliptic2 CSVs.
- Audited official Elliptic2 README and `preprocess_glass.py` source.
- Implemented streaming CSV / SQLite overlap and split-label audit.
- Passed a local **artificial fixture** unit test exercising official split and cross-split membership detection. A synthetic test is a software check, not real-data evidence.
- Included a trivial size-only baseline runner to use on Elliptic2 after the real files are available and the audit passes. **No real Elliptic2 metrics have been produced.**
