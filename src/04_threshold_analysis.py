"""
Operating-point (decision threshold) analysis for the GATE hybrid model.

A fixed 0.5 probability threshold is rarely the right operating point for a
fraud/AML classifier: institutions calibrate the threshold against their own
cost function (investigator capacity vs. tolerable missed-fraud rate). This
script reports GATE model performance across a range of thresholds and
identifies (a) the F1-optimal threshold and (b) a high-recall operating point
suitable for a "first-pass triage" deployment (flag broadly, route to human
investigators) consistent with the human-in-the-loop workflow described in
the white paper.
"""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

with open("results/full_results.json") as f:
    results = json.load(f)

test_df = pd.read_csv("results/test_set_with_gate_predictions.csv")
y_true = test_df["Class"].values
y_prob = test_df["gate_pred_proba"].values

thresholds = np.arange(0.05, 0.96, 0.01)
rows = []
for t in thresholds:
    y_pred = (y_prob >= t).astype(int)
    if y_pred.sum() == 0 and y_true.sum() == 0:
        continue
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fp_per_10k = (fp / len(y_true)) * 10000
    rows.append({
        "threshold": round(t, 2), "precision": p, "recall": r, "f1": f1,
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "fp_per_10k": fp_per_10k
    })

thresh_df = pd.DataFrame(rows)
thresh_df.to_csv("results/gate_threshold_sweep.csv", index=False)

best_f1_row = thresh_df.loc[thresh_df["f1"].idxmax()]
# high recall operating point: highest threshold that still achieves >= 0.90 recall
high_recall_candidates = thresh_df[thresh_df["recall"] >= 0.90]
high_recall_row = high_recall_candidates.loc[high_recall_candidates["threshold"].idxmax()] \
    if len(high_recall_candidates) > 0 else thresh_df.iloc[0]

print("=== F1-OPTIMAL OPERATING POINT ===")
print(best_f1_row)
print("\n=== HIGH-RECALL TRIAGE OPERATING POINT (recall >= 0.90) ===")
print(high_recall_row)

summary = {
    "f1_optimal": best_f1_row.to_dict(),
    "high_recall_triage": high_recall_row.to_dict(),
    "default_0.5": thresh_df.iloc[(thresh_df["threshold"] - 0.5).abs().argsort()[:1]].to_dict("records")[0]
}
with open("results/gate_threshold_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSaved: results/gate_threshold_sweep.csv, results/gate_threshold_summary.json")
