# GATE V2 / Elliptic: first external-dataset benchmark

Dataset uploaded by user as archive.zip. Three CSVs: 203,769 transaction feature rows; 234,355 edges; 203,769 label rows.

**This is an exploratory, end-of-time-step retrospective benchmark, NOT a reproduction of original GATE V1 and NOT a real-time or bank production evaluation.**

## Method
- Chronological partitions: steps 1–34 training (29,894 labeled), 35–41 validation (7,829 labeled), 42–49 test (8,841 labeled). Unknown labels omitted.
- All Elliptic transaction feature columns are used as-is; important warning: the source contains graph-derived features, so transaction-only is *not* necessarily graph-free.
- Additional time-step graph features built without edges to future-time-step nodes. Edges within the current step are included, so scoring is **retrospective end-of-step**, not at transaction arrival.
- Cached graph statistics for all 203,769 nodes are produced with an incremental union-find plus NetworkX clustering; compare code file benchmark_run.py. The incremental component-density proxy is **not** original SDAS.
- Common learner for all four configurations: scikit-learn HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15, l2_regularization=1, random_state=42), median imputation. Note: this is a resource-adjusted model compared with earlier prepared script (120 iterations).
- Select operating threshold using validation data; report all metrics only once on later test data.

## Results
See results/elliptic_results.csv for all numerical metrics. PR-AUC: transaction-only 0.5356405; +basic graph 0.5357301; +proxy 0.5356405; +graph & proxy 0.5357301. ROC-AUC 0.83735 versus 0.83565 for the basic-graph augmentation. These differences are extremely small; no statistically reliable gain has been demonstrated.

## Important limitations
1. Not original GATE stacked ensemble and not the original community-based Subgraph Density Asymmetry Score. Do not substitute these scores into GATE white paper or NIW brief.
2. Need verify data provenance and meaning of Elliptic aggregated features. Existing transaction features may already encode graph information.
3. No confidence intervals, repeated seeds, time-window stability or operating-point business cost analyses.
4. Elliptic is a blockchain transaction dataset, not regulated bank transaction monitoring or SAR decision-making data.
5. Retrospective within-time-step graph information cannot be claimed for individual real-time arrival predictions.
6. The experiment originally timed out in graph calculation; after caching, the four learner comparisons completed. Graph construction uses optimized DSU, preserving cumulative undirected component density in this implementation.
7. All graphs and results require independent review before publication or external testimonial reliance.

## Reproduce
Data not included in this results archive due to size. Unzip the three Elliptic CSV files to a single folder and edit the cache path in benchmark_run.py / evaluate_cached.py to match your workspace. Run graph generation once, then run evaluate_cached.py. Scripts use /mnt/data paths from the working session and should be made portable before distribution.
