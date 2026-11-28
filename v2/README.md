# Version 2.0 — research materials and provenance

**Source of truth:** `../docs/GATE_Version_2_0_Manuscript_2026-11-12.pdf`. Manuscript is a November 12, 2026 independent working paper associated with SSRN abstract 7078198.

## Important implementation distinction

V2 is a **scientific reassessment across distinct experimental implementations**, not a single new `src/v2_model.py` that directly replaces the V1 synthetic model. The manuscript distinguishes: the original synthetic ensemble, Elliptic tabular/graph comparisons, time-ordered learner stack, directed-GNN controls, Elliptic2 subgraph experiments, and sensitivity tests. Do not pool results across datasets or experiments.

The `research_experiments/` subfolders contain existing analytical scripts, reports, and small outputs copied from source archives. Their original source archives are listed in `source_provenance.json`. Inclusion documents what was available; it does not mean every experiment was independently rerun or audited for dependency completeness in this GitHub update.

## Experiment folders

- `m8_matched_elliptic/`: retrospective matched Elliptic ablations and uncertainty analyses. Scripts may require missing cached features and external dataset packages.
- `m9_chronological_stack/`: chronological learner-stack analogue, not an unchanged replica of V1.
- `elliptic_exploratory/`: independent exploratory baseline code and small results.
- `elliptic2_starter/`, `elliptic2_structure/`, `elliptic2_directed/`: exploratory Elliptic2 methodology and notebooks. Not all reproduce figures in the final paper.
- `synthetic_followup/`: distinct synthetic benchmark investigations; **these do not establish real Bitcoin or bank performance**.

## Dataset access and constraints

Obtain Elliptic and Elliptic2 datasets from their original published sources under their terms. No private customer transactions, bank SAR labels, proprietary files or large cached serialized arrays are provided here. Scripts may require path adjustments and recreated intermediate features. Validate dataset hashes, data permissions, package versions, split periods, label treatment, and metric definitions before comparing results.

- Elliptic: train periods 1–34, validation 35–41, test 42–49 in the described V2 chronological analysis; retrospective time-step granularity, *not* a live event stream.
- Unknown labels must **not** be reclassified as legitimate.
- Thresholds for proposed future confirmatory testing should be fixed using validation data, never tuned against test outcomes.
- Historical V2 evaluation partitions were inspected during iterative experimentation; V2 results are exploratory.

## Published quantitative caveats

- Original synthetic V1 stack AP 0.8126 vs simpler gradient boosting AP 0.8241.
- V1 synthetic overall positive-label prevalence 1.2%; original test positive-label prevalence 139/7,500 = 1.853%.
- Final fixed three-seed Elliptic: local 93 features AP 0.5282; graph-only four AP 0.0564; combined 97 AP 0.5284. The 0.0002 difference does **not** establish a meaningful benefit.
- The original repository uses engineered graph and temporal features; it does not implement a trained GNN or LSTM as asserted in some earlier summaries. A later separate directed-GNN comparator is a different experiment.
- Original Shapley-style analysis was restricted to selected features and a sample, not independently applied to every individual decision.
- No U.S. financial institution pilot, prospective outcomes, human-factor study, or real-time validation has been performed.

## Minimum validation before claiming full reproduction

1. Obtain source benchmark datasets legally and verify versions and hashes.
2. Freeze code commit, environment packages, and all feature-cache generation scripts.
3. Recreate chronological partitions and specify scoring-information availability at each time.
4. Run all fixed seeds and regenerate tables and figures from raw data.
5. Verify no test-label leakage in tuning, feature generation, model selection, or claimed intervals.
6. Obtain independent replication by a reviewer who did not select models after inspecting test results.

Until then, this is a **public audit trail and research archive**, not a independently verified, one-command reproduction package.
