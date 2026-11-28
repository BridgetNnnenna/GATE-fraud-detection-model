# GATE Milestone 9 — Time-Ordered Learner-Stack Evaluation (Elliptic)

**Date:** 2026-11-03
**Research stage:** Exploratory reproduction and validation, not independent banking institution testing or a peer-reviewed finding.

## Goal
Determine whether the ensemble *learner architecture* from the original GATE repository (Random Forest, Gradient Boosting, MLP, logistic meta-model) adds discriminatory value against a matched HistGradientBoosting baseline when adapted to Elliptic, and whether the earlier cached basic graph plus SDAS-inspired features provide additional signal.

## Dataset / task
- Elliptic Bitcoin real-world transaction graph; **Bitcoin illicit/licit attribution task, not conventional bank AML or SAR determination**.
- Use known labels only: `class=1` illicit-attributed and `class=2` licit-attributed; discard unknown from supervised score calculation.
- Time steps 1–34 training; 35–41 validation; 42–49 held-out chronological test. This test period was previously examined in GATE research, and therefore is **not a pristine untouched holdout**.
- Note: 93 of the 165 supplied Elliptic variables represent local features and 72 are already neighborhood aggregates. The 165-feature comparator already contains graph information.

## Architectures
1. **HGB40 comparator**: `HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,l2_regularization=1,random_state=42)`, matching the Milestone 8 setup.
2. **GATE learner stack analogue** using original repository's learner hyperparameters:
   - Random Forest: 150 trees, max depth 10, class-weight balanced.
   - GradientBoostingClassifier: 100 estimators, max depth 3, learning rate 0.1.
   - MLP: hidden layers (32,16), max 200 iterations, early stopping.
   - Balanced logistic regression meta-classifier.
   - **Change** from original repo: expanding-window out-of-fold meta-features (train to step 19 and predict 20–24; train to 24/predict 25–29; train to 29/predict 30–34). The original `cv=3` could train an earlier-fold's meta-features on later transactions; not appropriate for chronological evaluation.
   - Median imputation and scaling fit only on each training fold; refit on all train steps after meta stage.

## Feature comparisons
- `original_165`: all 165 supplied Elliptic features (including neighborhood aggregates).
- `plus_graph_sdas_172`: same 165 plus cached six basic graph statistics and `sdas_louvain` computed at end-of-time-step. The SDAS approximation is not the full original GATE V1 SDAS implementation.

## Metrics
- Primary: `average_precision_score` (AP), often informally called PR-AUC, but distinct from trapezoidal PR curve integration.
- Secondary: ROC-AUC and a **retrospective capacity** diagnostic for top 1%, 2%, and 5% among *labeled test transactions*. This ranking is not a real-world alert threshold, and its denominator excludes transactions of unknown label.
- Uncertainty: preliminary time-step block bootstrap over eight test steps; limitations of eight-block intervals must be explicit.

## Key limitations
- No event timestamp within a step for real-time arrival-time validation; graph and community features may use same-snapshot connections unavailable at transaction arrival.
- Elliptic lacks original GATE customer KYC, bank account identities, transaction amount in native business meaning, and original account history/temporal engineered features. This is an architecture adaptation, **not complete original GATE code behavior**.
- Single dataset, single predetermined seed, limited time-blocks. Test data has been examined in earlier exploratory experiments. Do not claim robust generalization, operational cost savings, fraud prevention or real-time interdiction.
- Exact reproducibility depends on input ordering, dataset provenance and software versions. Raw data is referenced separately, not included in research ZIP.

## Reproduction
Place `archive.zip` (Elliptic CSV source) and `GATE-fraud-detection-model-main.zip` in the parent of this folder. Run `python run_m9.py`. The graph and SDAS cache `.pkl` files are derived from prior Milestone 8. They should not be used from untrusted external origins as pickle is executable.
