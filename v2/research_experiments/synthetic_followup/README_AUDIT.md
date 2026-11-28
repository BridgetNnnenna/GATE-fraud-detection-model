# GATE V2 — experimental sandbox (not the published GATE model)

## Files
- `original_src_read_only/`: unmodified original scripts from uploaded repository, for comparison only.
- `gate_v2_experiment.py`: independent, simplified synthetic experiment implementing streaming, prior-event-only transaction features, 60/20/20 chronological splits, validation-only threshold selection, and matched-estimator ablation comparisons.
- `results/v2_results.json` and `results/v2_ablation_results.csv`: results for this NEW experiment only.
- `run_log.txt`: execution output.

## Critical limitations
- This is a newly generated synthetic dataset, **not a rerun or corrected reproduction of the original published dataset**. Do not substitute these metrics for published 0.983 ROC-AUC/0.813 PR-AUC.
- Synthetic class labels are deliberately associated with repeated ring paths and statistical feature shifts; the generator is not validated against any financial institution or independent benchmark.
- Graph features are simple historical in-degree, out-degree, and flow imbalance, **not** the original network-wide metrics or novel subgraph density asymmetry score. No GNN or LSTM is trained. No production AML claims are supported.
- Model family is held constant across ablations (HistGradientBoostingClassifier) and test thresholds are chosen from validation data; selection of features, algorithm, and synthetic generator was not preregistered and could influence findings.
- The final model is not demonstrably better on PR-AUC than the tabular-only comparison. A dataset and graph whose fraud patterns are less algorithmically injected is a necessary next step.
- Existing scripts in `original_src_read_only` remain unchanged. No locked petition, original paper, or GitHub repository was altered.

## Run
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python gate_v2_experiment.py`

## Research next steps
1. Reconstruct a timestamped transaction graph from real or suitable public transactions rather than separate, static graph and transactions.
2. Compute original graph metrics on graph snapshots up to transaction time t, **never** using future edges.
3. Use a temporal train/validation/test protocol with strict past-only features and documented metrics/uncertainty over multiple seeds.
4. Run same-estimator ablations with and without graph/temporal signals; compare operational precision at fixed analyst workload.
5. Obtain technically qualified independent review before changing paper claims.

## Follow-up experiment: historical graph SDAS prototype (2026-10-13)
- File: `gate_v2_graph_score.py`, results: `results/v2_graph_score_results.json` and `results/v2_graph_score_comparison.csv`.
- Graph built only from earlier transactions; a new snapshot is taken every 5,000 transactions. The first block has an empty historical graph. Feature values are deliberately stale within blocks, so this is **not** real-time graph scoring. Original graph/community features were static and leaked future topology relative to individual events.
- For computational practicality this experiment uses the original-inspired SDAS formula with historical node clustering, degree imbalance, and density of greedily detected communities; it is **not** a corrected rerun of the original paper or proof of a novel technique.
- In this one run, PR-AUC: transaction-only 0.32495; + graph primitives 0.33177; + SDAS 0.33847; + both 0.34783. At a 1% alert budget, the last configuration finds 19 of the test's 60 synthetic frauds, vs 18 for transaction-only. Small absolute change; no uncertainty interval or multi-seed reliability yet.
- Caveats: synthetic fraud patterns and rings explicitly constructed; five snapshots use future-free but delayed graph information; dataset generation depends on target labels; community recomputation costly; PR-AUC improvements are not evidence of production benefit; no time-safe live deployment or external independent validation.
- Next: multiple random seeds, external independent data with actual transaction-linked edges, realistic feature drift, and measure compute latency/scale; compare full graph+SDAS to same graph primitives across multiple datasets.
