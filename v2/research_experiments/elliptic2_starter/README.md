# GATE — Milestone 11 Elliptic2 Research Starter Package

**Status:** Offline validation tooling only. Does **not** contain Elliptic2 data or performance results.

## Dataset
Download the five original CSVs from https://www.kaggle.com/datasets/ellipticco/elliptic2-data-set following the official MITIBMxGraph/Elliptic2 README. Place into a folder `dataset/`, or pass a different absolute folder path. Do not upload public copies of raw data to GitHub; respect the license.

The dataset is large (~24 GB compressed, ~83 GB uncompressed), so use an environment with sufficient disk (often >100 GB when accounting for temporary files). This container does not have that space available. No special GitHub integration is needed for local data analysis.

## Audit
```bash
python audit_elliptic2.py --dataset /path/to/dataset --output /path/to/outputs/audit
```
Outputs:
- `audit_results.json`: dataset header check, label counts, split distribution, cross-split entity membership, duplicate membership, input fingerprints.
- `official_split_manifest.csv`: ID, label, train/val/test, node count, first-seen rank.

**Important:** Mirrors the *official preprocessing example's* first-seen modulo-ten assignment. This is not automatically an ideal independent test split. Evaluate overlap and label balance first.

## Basic baseline (once audit passes)
```bash
python run_size_baselines.py --manifest /path/to/outputs/audit/official_split_manifest.csv --output /path/to/outputs/size_only
```
This is only a trivial baseline to verify a supervised pipeline. It does not run GATE or GLASS and will not establish technical superiority.

## Local artificial-fixture test
```bash
python test_audit.py
```
This checks the audit script only. It does not use Elliptic2.

## Research method
See `PROTOCOL.md` for predeclared model comparisons, leakage controls, metrics, and stopping gates. No alteration was made to the original GATE repository, SSRN paper, or NIW materials.
