# GATE: Graph-Augmented Temporal Ensemble

**Explainable, hybrid AI architecture for real-time fraud detection and anti-money-laundering (AML) compliance**

This repository contains the full implementation, training pipeline, and evaluation code for the GATE model, developed as part of ongoing independent research into explainable artificial intelligence for financial fraud detection and AML compliance in the U.S. financial services sector. It is submitted as supporting technical evidence for a proposed research endeavor in this field, and accompanies a full technical white paper (see `docs/`).

## What this repository demonstrates

- A working, end-to-end, hybrid fraud/AML detection pipeline combining:
  - **Graph-theoretic network features** (an interpretable, auditable stand-in for a trained Graph Neural Network) — degree, PageRank, clustering coefficient, community detection, and a custom **Subgraph Density Asymmetry Score** designed to flag money-laundering ring topology
  - **Temporal/behavioral features** (an interpretable stand-in for a trained LSTM) — transaction velocity, time-since-last-transaction, deviation from an account's own behavioral baseline
  - A **stacked ensemble classifier** (Random Forest + Gradient Boosting + MLP, combined via logistic regression meta-learning)
  - A **dual explainability layer** — permutation importance and exact Shapley-value attribution, computed independently and cross-validated against each other
- A rigorous **temporal (walk-forward) evaluation methodology**, avoiding the data leakage that random k-fold cross-validation introduces in time-series fraud data
- **Adversarial robustness testing**, including honest disclosure of a measured vulnerability to targeted mimicry attacks
- Full reproducibility: every number reported in the accompanying white paper traces to code in this repository, run against a fixed random seed

## Key results

| Model | ROC-AUC | PR-AUC | Precision (F1-opt.) | Recall (F1-opt.) |
|---|---|---|---|---|
| Logistic Regression (tabular only) | 0.726 | 0.163 | — | — |
| Random Forest (tabular only) | 0.989 | 0.780 | — | — |
| Gradient Boosting (tabular+temporal) | 0.979 | 0.824 | — | — |
| **GATE Hybrid (tabular+temporal+graph)** | **0.983** | **0.813** | **65.3%** | **78.4%** |

Full metrics, confusion matrices, and threshold sweep data are in `results/`.

## Important disclosure on data

This environment had no access to licensed institutional transaction data or to live downloads of the public benchmark datasets referenced in the literature (the Kaggle/ULB European Credit Card Fraud dataset and the Elliptic Bitcoin AML dataset). All data used here is **synthetically generated** (`src/01_generate_data.py`), constructed to mirror the documented statistical structure, schema, and known typological patterns (fraud class imbalance, laundering-ring fan-in/fan-out topology) of those benchmarks and of real-world fraud/AML behavior as described in the academic and regulatory literature.

This is disclosed here, in the white paper, and in every document that cites this work, as a **prototype validation of the model architecture and methodology** — not a claim of production-scale institutional validation. The next stage of this research is validation against real, licensed, or institutionally sandboxed transaction data. See the white paper's "Limitations and Future Validation Plan" section for full detail.

## Repository structure

```
gate-model-repo/
├── src/                          Pipeline scripts, run in numerical order
│   ├── 01_generate_data.py       Synthetic transaction + account-graph data generation
│   ├── 02_feature_engineering.py Temporal/behavioral + graph-theoretic feature engineering
│   ├── 03_train_evaluate.py      Trains all 4 models, temporal holdout evaluation
│   ├── 04_threshold_analysis.py  Operating-point (decision threshold) optimization
│   ├── 05_explainability.py      Permutation importance + exact Shapley value computation
│   ├── 06_adversarial_test.py    Adversarial robustness testing (perturbation + mimicry attacks)
│   └── 07_generate_figures.py    Generates all figures used in the white paper
├── data/                         Small reference files (ground-truth ring membership)
│                                 NOTE: large generated CSVs are not tracked in git (see below)
│                                 — run 01_generate_data.py to regenerate them exactly
├── results/                      All evaluation outputs (metrics, threshold sweeps, Shapley values)
├── figures/                      All figures from the white paper (PNG)
└── docs/                         Technical white paper (PDF)
```

## Reproducing these results

```bash
pip install pandas numpy scikit-learn networkx matplotlib scipy

python src/01_generate_data.py           # generates data/transactions.csv, account_graph.gexf, etc.
python src/02_feature_engineering.py     # generates data/model_ready_dataset.csv
python src/03_train_evaluate.py          # trains all models, writes results/
python src/04_threshold_analysis.py      # operating-point analysis
python src/05_explainability.py          # permutation importance + Shapley values
python src/06_adversarial_test.py        # adversarial robustness tests
python src/07_generate_figures.py        # regenerates all figures
```

All scripts use a fixed random seed (`RNG_SEED = 42`), so results are exactly reproducible.

## Notable validation finding

As an internal sanity check during development, four features were deliberately given an injected statistical fraud signal during synthetic data generation (unknown to the explainability methods at analysis time). Both permutation importance and exact Shapley-value attribution — computed independently, using different underlying mathematics — correctly and exclusively identified those same four features as the dominant drivers of the model's classifications. This cross-method agreement is direct evidence of explanation fidelity: the explainability layer is describing what the model is actually doing, not producing plausible-looking but disconnected output. Full detail in the white paper, Section 7.

## Author

Bridget Nnenna Chukwu
M.S., Agribusiness and Applied Economics, North Dakota State University
Independent research in explainable AI for financial fraud detection and AML compliance

## License

MIT License — see `LICENSE`.
