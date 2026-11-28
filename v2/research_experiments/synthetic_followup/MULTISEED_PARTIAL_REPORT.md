# GATE V2: Preliminary multi-seed follow-up (2026-10-13)

**Status: incomplete reproducibility assessment.** Two completed runs of the independent synthetic experiment, seeds 42 and 11. The next planned run (seed 22) timed out during graph community computation, and seeds 33, 44, 55 were not run. No five-seed claim should be made.

The full graph+SDAS model has PR-AUC 0.3478 (seed 42) and 0.4530 (seed 11), versus 0.3250 and 0.4458 for tabular-only. Incremental PR-AUC of SDAS on top of graph primitives was +0.0161 (seed 42) and +0.0222 (seed 11). These two runs do not establish statistical reliability. The graph+SDAS model does not always have a higher ROC-AUC than tabular-only; seed 11 ROC-AUC was 0.9027 compared with 0.9170 for tabular-only.

**Critical limitations:** Only two seeds; artificially planted fraud patterns; engineered graph signals; very expensive community detection; no real AML transaction validation; no claim of production readiness or verified novelty; graph metrics are prior-only snapshots but stale for up to 5,000 events; model hyperparameters fixed but synthetic generator and design not preregistered.

**Next methodological change:** Speed up/prune the community computation or cache snapshots before completing 10-20 seeds, then calculate intervals and test across changed fraud-generating scenarios; move to an independently sourced graph benchmark.

**Original research and petition unchanged.** This is experimental working evidence, not for direct substitution into Exhibit 6.
