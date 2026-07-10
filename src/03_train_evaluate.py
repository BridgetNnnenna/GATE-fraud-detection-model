"""
Training and evaluation for the GATE (Graph-Augmented Temporal Ensemble) model
and baseline comparators.

Methodology notes (mirrored from the petitioner's own prior published
methodology, applied honestly here):
  - TEMPORAL (walk-forward) holdout, not random k-fold, to avoid leakage and
    to simulate realistic deployment where the model must generalize to
    transactions occurring after its training window.
  - Class imbalance handled via class_weight balancing rather than naive
    oversampling, to avoid synthetic-duplication artifacts inflating scores.
  - Metrics reported beyond accuracy: Precision, Recall, F1, ROC-AUC, PR-AUC,
    false positive rate per 10,000 transactions, and inference latency --
    the same operationally meaningful KPIs specified in the methodology.
"""

import pandas as pd
import numpy as np
import json
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve, confusion_matrix
)

df = pd.read_csv("data/model_ready_dataset.csv")
df = df.sort_values("Time").reset_index(drop=True)

# ---------------------------------------------------------------
# Temporal (walk-forward) split: first 70% of the time-ordered stream
# trains the model; the final 30% (strictly later in time) is held out.
# ---------------------------------------------------------------
split_idx = int(len(df) * 0.70)
train_df = df.iloc[:split_idx].copy()
test_df = df.iloc[split_idx:].copy()

pca_cols = [c for c in df.columns if c.startswith("V")]
tabular_only_features = pca_cols + ["Amount"]

temporal_features = [
    "time_since_last_txn", "velocity_1hr", "amount_zscore_vs_self", "txn_seq_in_account"
]

graph_features = [
    "degree", "in_degree", "out_degree", "pagerank", "clustering_coef",
    "core_number", "community_density", "flow_imbalance", "subgraph_density_asymmetry"
]

feature_sets = {
    "A_Tabular_Baseline (Logistic Regression)": tabular_only_features,
    "B_Tabular_Baseline (Random Forest)": tabular_only_features,
    "C_Tabular+Temporal (Gradient Boosting)": tabular_only_features + temporal_features,
    "D_GATE_Hybrid (Tabular+Temporal+Graph, stacked ensemble)":
        tabular_only_features + temporal_features + graph_features,
}

y_train = train_df["Class"].values
y_test = test_df["Class"].values

results = {}
predictions_store = {}

def evaluate(name, y_true, y_prob, y_pred, fit_time, infer_time_per_txn_ms):
    fpr_full, tpr_full, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fp_per_10k = (fp / len(y_true)) * 10000
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "fp_per_10k_txns": fp_per_10k,
        "fit_time_sec": fit_time,
        "inference_ms_per_txn": infer_time_per_txn_ms,
        "roc_curve": {"fpr": fpr_full.tolist(), "tpr": tpr_full.tolist()},
        "pr_curve": {"precision": prec_curve.tolist(), "recall": rec_curve.tolist()},
    }

# --- Model A: Logistic Regression on tabular-only features ---
name = "A_Tabular_Baseline (Logistic Regression)"
feats = feature_sets[name]
scaler = StandardScaler().fit(train_df[feats])
Xtr = scaler.transform(train_df[feats])
Xte = scaler.transform(test_df[feats])
t0 = time.time()
clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
clf.fit(Xtr, y_train)
fit_time = time.time() - t0
t0 = time.time()
y_prob = clf.predict_proba(Xte)[:, 1]
infer_ms = (time.time() - t0) / len(Xte) * 1000
y_pred = (y_prob >= 0.5).astype(int)
results[name] = evaluate(name, y_test, y_prob, y_pred, fit_time, infer_ms)

# --- Model B: Random Forest on tabular-only features ---
name = "B_Tabular_Baseline (Random Forest)"
feats = feature_sets[name]
Xtr = train_df[feats].values
Xte = test_df[feats].values
t0 = time.time()
clf = RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced",
                              random_state=42, n_jobs=-1)
clf.fit(Xtr, y_train)
fit_time = time.time() - t0
t0 = time.time()
y_prob = clf.predict_proba(Xte)[:, 1]
infer_ms = (time.time() - t0) / len(Xte) * 1000
y_pred = (y_prob >= 0.5).astype(int)
results[name] = evaluate(name, y_test, y_prob, y_pred, fit_time, infer_ms)
rf_model_for_shap = clf
rf_features_for_shap = feats

# --- Model C: Gradient Boosting on tabular+temporal features ---
name = "C_Tabular+Temporal (Gradient Boosting)"
feats = feature_sets[name]
Xtr = train_df[feats].values
Xte = test_df[feats].values
t0 = time.time()
clf = GradientBoostingClassifier(n_estimators=250, max_depth=4, learning_rate=0.08,
                                  random_state=42)
clf.fit(Xtr, y_train)
fit_time = time.time() - t0
t0 = time.time()
y_prob = clf.predict_proba(Xte)[:, 1]
infer_ms = (time.time() - t0) / len(Xte) * 1000
y_pred = (y_prob >= 0.5).astype(int)
results[name] = evaluate(name, y_test, y_prob, y_pred, fit_time, infer_ms)

# --- Model D: GATE Hybrid -- stacked ensemble on tabular+temporal+graph features ---
name = "D_GATE_Hybrid (Tabular+Temporal+Graph, stacked ensemble)"
feats = feature_sets[name]
scaler2 = StandardScaler().fit(train_df[feats])
Xtr = scaler2.transform(train_df[feats])
Xte = scaler2.transform(test_df[feats])

base_learners = [
    ("rf", RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced",
                                   random_state=42, n_jobs=-1)),
    ("gb", GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                       random_state=42)),
    ("mlp", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, random_state=42,
                           early_stopping=True)),
]
stacked = StackingClassifier(
    estimators=base_learners,
    final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
    stack_method="predict_proba",
    cv=3,
    n_jobs=-1,
)
t0 = time.time()
stacked.fit(Xtr, y_train)
fit_time = time.time() - t0
t0 = time.time()
y_prob = stacked.predict_proba(Xte)[:, 1]
infer_ms = (time.time() - t0) / len(Xte) * 1000
y_pred = (y_prob >= 0.5).astype(int)
results[name] = evaluate(name, y_test, y_prob, y_pred, fit_time, infer_ms)
gate_model = stacked
gate_scaler = scaler2
gate_features = feats

# ---------------------------------------------------------------
# Save results summary
# ---------------------------------------------------------------
summary_rows = []
for name, r in results.items():
    summary_rows.append({
        "Model": name,
        "Precision": round(r["precision"], 4),
        "Recall": round(r["recall"], 4),
        "F1": round(r["f1"], 4),
        "ROC_AUC": round(r["roc_auc"], 4),
        "PR_AUC": round(r["pr_auc"], 4),
        "FP_per_10k_txns": round(r["fp_per_10k_txns"], 2),
        "TruePositives": r["true_positives"],
        "FalseNegatives": r["false_negatives"],
        "FalsePositives": r["false_positives"],
        "Fit_time_sec": round(r["fit_time_sec"], 3),
        "Inference_ms_per_txn": round(r["inference_ms_per_txn"], 5),
    })
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("results/model_comparison_summary.csv", index=False)
print(summary_df.to_string(index=False))

with open("results/full_results.json", "w") as f:
    json.dump(results, f)

# persist test set + predictions of the GATE model for downstream explainability
test_df_out = test_df.copy()
test_df_out["gate_pred_proba"] = gate_model.predict_proba(gate_scaler.transform(test_df[gate_features]))[:, 1]
test_df_out.to_csv("results/test_set_with_gate_predictions.csv", index=False)

import pickle
with open("results/gate_model.pkl", "wb") as f:
    pickle.dump({"model": gate_model, "scaler": gate_scaler, "features": gate_features}, f)
with open("results/rf_model.pkl", "wb") as f:
    pickle.dump({"model": rf_model_for_shap, "features": rf_features_for_shap}, f)

print("\nSaved: results/model_comparison_summary.csv, results/full_results.json, "
      "results/test_set_with_gate_predictions.csv, results/gate_model.pkl")
