"""
Explainability module for the GATE model.

Two complementary, model-agnostic techniques are used:

  (1) Permutation importance (sklearn.inspection): measures the drop in
      model performance (ROC-AUC) when a single feature's values are
      randomly shuffled, holding all else constant. Computed on the full
      feature set used by the GATE model.

  (2) Exact Shapley values (brute-force marginal contribution): Shapley
      values are a game-theoretic attribution method (the same underlying
      concept SHAP approximates for large models). Because the SHAP library
      is not available in this offline environment, exact Shapley values are
      computed here directly from the mathematical definition for a reduced
      "explainability feature set" (the top features identified by
      permutation importance), which keeps the 2^n coalition enumeration
      computationally tractable while remaining a mathematically exact
      (not approximated) attribution.

This dual approach is disclosed transparently in the white paper: production
deployment would use the `shap` library's optimized TreeExplainer for
full-feature-set, per-transaction explanations; the method here demonstrates
the same underlying principle with exact, auditable arithmetic.
"""

import pandas as pd
import numpy as np
import pickle
import itertools
import json
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

with open("results/gate_model.pkl", "rb") as f:
    gate = pickle.load(f)
model = gate["model"]
scaler = gate["scaler"]
features = gate["features"]

test_df = pd.read_csv("results/test_set_with_gate_predictions.csv")
y_test = test_df["Class"].values
X_test_raw = test_df[features]
X_test = scaler.transform(X_test_raw)

# ---------------------------------------------------------------
# (1) Permutation importance
# ---------------------------------------------------------------
# subsample for speed while keeping the result statistically meaningful
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(X_test), size=min(3000, len(X_test)), replace=False)
X_sample = X_test[sample_idx]
y_sample = y_test[sample_idx]

perm_result = permutation_importance(
    model, X_sample, y_sample, scoring="roc_auc", n_repeats=8, random_state=42, n_jobs=-1
)

perm_df = pd.DataFrame({
    "feature": features,
    "importance_mean": perm_result.importances_mean,
    "importance_std": perm_result.importances_std,
}).sort_values("importance_mean", ascending=False).reset_index(drop=True)

perm_df.to_csv("results/permutation_importance.csv", index=False)
print("=== PERMUTATION IMPORTANCE (top 10) ===")
print(perm_df.head(10).to_string(index=False))

# ---------------------------------------------------------------
# (2) Exact Shapley values on the top-K features (brute-force)
# ---------------------------------------------------------------
TOP_K = 8
top_features = perm_df.head(TOP_K)["feature"].tolist()
other_features = [f for f in features if f not in top_features]

# baseline value for "absent" features = their mean in the training-scaled space (0, since standardized)
feature_idx = {f: i for i, f in enumerate(features)}

def model_predict_proba_subset(X_full):
    return model.predict_proba(X_full)[:, 1]

def shapley_values_for_instance(x_instance, background_mean, top_feats):
    """Exact Shapley value computation via brute-force coalition enumeration
    over the top_feats subset; all other features held at background_mean."""
    n = len(top_feats)
    shap_vals = {f: 0.0 for f in top_feats}
    idxs = [feature_idx[f] for f in top_feats]

    def value_function(coalition_mask):
        x = background_mean.copy()
        for j, present in zip(idxs, coalition_mask):
            if present:
                x[j] = x_instance[j]
        return model_predict_proba_subset(x.reshape(1, -1))[0]

    all_masks = list(itertools.product([0, 1], repeat=n))
    cache = {mask: value_function(np.array(mask)) for mask in all_masks}

    from math import factorial
    for fi, feat in enumerate(top_feats):
        total = 0.0
        for mask in all_masks:
            if mask[fi] == 1:
                continue
            mask_with = list(mask)
            mask_with[fi] = 1
            mask_with = tuple(mask_with)
            s = sum(mask)
            weight = (factorial(s) * factorial(n - s - 1)) / factorial(n)
            marginal = cache[mask_with] - cache[mask]
            total += weight * marginal
        shap_vals[feat] = total
    return shap_vals

background_mean = X_test.mean(axis=0)

# compute exact Shapley values for a representative sample of fraud-flagged
# and legitimate transactions
fraud_idx_pool = np.where(y_test == 1)[0]
legit_idx_pool = np.where(y_test == 0)[0]
sample_fraud = rng.choice(fraud_idx_pool, size=min(25, len(fraud_idx_pool)), replace=False)
sample_legit = rng.choice(legit_idx_pool, size=min(25, len(legit_idx_pool)), replace=False)
sample_all = np.concatenate([sample_fraud, sample_legit])

shap_records = []
for i in sample_all:
    x_i = X_test[i]
    sv = shapley_values_for_instance(x_i, background_mean, top_features)
    sv["true_label"] = int(y_test[i])
    sv["predicted_proba"] = float(model.predict_proba(x_i.reshape(1, -1))[0, 1])
    shap_records.append(sv)

shap_df = pd.DataFrame(shap_records)
shap_df.to_csv("results/exact_shapley_values_sample.csv", index=False)

mean_abs_shap = shap_df[top_features].abs().mean().sort_values(ascending=False)
print("\n=== MEAN |EXACT SHAPLEY VALUE| ACROSS SAMPLED TRANSACTIONS (top features) ===")
print(mean_abs_shap.to_string())

mean_abs_shap.to_csv("results/mean_abs_shapley.csv", header=["mean_abs_shapley"])

print("\nSaved: results/permutation_importance.csv, results/exact_shapley_values_sample.csv, "
      "results/mean_abs_shapley.csv")
