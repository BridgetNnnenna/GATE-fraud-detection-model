# GATE V2: Optimized multiseed experiment (8 completed seeds)

This experiment replaces greedy modularity community detection with seeded Louvain community detection to reduce execution cost. This is a **different method**, and results must not be pooled with the original two-seed experiment. It retains prior-only graph snapshots, 60/20/20 chronological splits, and a matched gradient boosting classifier across feature sets.

See `results/optimized_8seed_details.csv`, `results/optimized_8seed_summary.csv`, and `results/optimized_8seed_statistics.json` for exact results. Eight seeds (42, 11, 22, 33, 44, 55, 66, 77) finished. Seeds 88 and 99 did not finish; the batch timed out.

## Important limitations
- Simulated labels and ring construction are engineered and may favor network features; no institutional data are used.
- The historical graph is updated only each 5,000 transactions; this is not streaming deployment.
- The SDAS implementation is a simplified *original-inspired* score, not exact reproduction of the published full model.
- Repeated random seeds from one data generator are not independent real-world benchmarks.
- The use of Louvain changes methodological details compared with the initial graph-score experiment.
- No claim about commercial deployment, novelty, or realistic bank fraud-detection efficacy is warranted.
