# GATE: Graph-Augmented Temporal Ensemble — Version 2.0

**Independent research working paper and exploratory reproducibility archive**  
**Author:** Bridget Nnenna Chukwu  
**Manuscript date:** November 12, 2026  
**SSRN abstract:** https://ssrn.com/abstract=7078198

> **Research status:** This is an exploratory retrospective study, not an operational fraud detection product. There is no U.S. bank deployment, independent confirmatory validation, demonstrated real-time performance, measured reduction in financial crime, or proven investigator usability.

## What this repository contains

GATE examines whether financial transaction attributes, temporal summaries, and network-derived information improve financial-crime screening, and how such predictions might be evaluated and explained. Version 2.0 **reassesses and qualifies** the earlier synthetic prototype, rather than asserting that graph complexity always adds value.

The authoritative report is **[GATE Version 2.0 manuscript](docs/GATE_Version_2_0_Manuscript_2026-11-12.pdf)**. See [V2 overview](v2/README.md) for research code scope, provenance, known limitations, and dataset setup. See [research result summary](v2/RESULTS_SUMMARY.md) for properly matched comparisons.

## Key findings (do not mix experiments)

| Experiment | Average precision (AP) | Interpretation |
|---|---:|---|
| Original synthetic GATE stack | 0.8126 | Below original gradient boosting comparator |
| Original synthetic gradient boosting | 0.8241 | Better on AP in this comparison |
| Elliptic, 93 local attributes, matched 3-seed experiment | 0.5282 | Strong tabular baseline |
| Elliptic, 4 graph descriptors alone, same study | 0.0564 | Weak graph-only baseline |
| Elliptic, 93 local + 4 graph, same study | 0.5284 | Negligible increment; no reliable graph benefit established |

All AP values above are specific to their stated experimental conditions. The original graph statistics were computed on the full graph before the temporal split, and the original optimal threshold was selected on the test labels. Version 2.0 makes these limitations explicit; it does **not** retroactively repair the original results. Real-data experiments used previously examined partitions and are **exploratory**, not independent confirmatory replications.

## Repository map

- `docs/GATE_Version_2_0_Manuscript_2026-11-12.pdf` — current scientific statement and limitations.
- `v2/` — Version 2.0 research notes and selected historical experiment scripts/results, **not a turnkey, end-to-end reproduction of every reported figure**.
- `src/` — **original synthetic V1 prototype code**, retained to support transparent comparison. These scripts are *not* the Version 2.0 Elliptic pipeline.
- `results/`, `figures/`, `data/` — archived V1 outputs and reference files; **not V2 operational evidence**.
- `docs/GATE_Model_White_Paper.pdf` — archived original white paper; the V2 manuscript supersedes its unqualified interpretations.
- `legacy/README_v1_original.md` — exact earlier README for historical traceability.
- `CHANGELOG.md` — record of research and public-documentation changes.
- `GITHUB_UPDATE_GUIDE.md` — steps to update the existing GitHub repository without deleting its history.

## Reproduction boundary

The repository preserves the original synthetic pipeline and **selected source scripts and saved outputs** from later exploratory experiments. Some V2 scripts expect separately obtained Elliptic/Elliptic2 benchmark files or intermediate feature caches that are **not redistributed** here. Some outputs were generated from source packages whose complete environments are not archived in this release. Do not claim that running one command will reproduce the entire Version 2.0 paper. Begin with `v2/README.md` and individual experiment reports.

## Research direction

The planned next steps are (1) independent time-aware replication, (2) matched model and graph-feature evaluations, (3) analyst-oriented explanations supported by verifiable transaction evidence, (4) appropriately authorized institutional/sandbox validation where feasible, and (5) published protocols and limitations. These are future aims rather than completed deployments or partnerships.

## Licensing, data and ethical use

Existing repository source files retain the repository's MIT license; original third-party datasets may have different licensing terms. No licensed bank records, proprietary customer data, suspicious activity reports, or private reviewer correspondence are included. **Do not use this research prototype for live customer decisions.**

For research details or corrections, open a GitHub issue or consult the manuscript and version history.
