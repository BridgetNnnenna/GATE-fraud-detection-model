"""
Adversarial robustness testing for the GATE model.

Two attack simulations, consistent with the adversarial-ML testing
methodology described in the white paper:

  (1) Feature perturbation attack: small, bounded perturbations added to the
      key discriminative features (identified by the explainability module)
      to simulate an adversary probing for the decision boundary.

  (2) Mimicry attack: fraudulent transactions are perturbed to move their
      feature values partway toward the legitimate-class centroid, simulating
      an adversary deliberately shaping fraudulent transactions to resemble
      normal behavior (a documented real-world evasion tactic).

Recall on the fraud class is the key metric under attack, since evasion
attacks specifically aim to convert true positives into false negatives.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import recall_score, precision_score, f1_score

with open("results/gate_model.pkl", "rb") as f:
    gate = pickle.load(f)
model = gate["model"]
scaler = gate["scaler"]
features = gate["features"]

test_df = pd.read_csv("results/test_set_with_gate_predictions.csv")
y_test = test_df["Class"].values
X_test_raw = test_df[features].values
X_test = scaler.transform(X_test_raw)

fraud_idx = np.where(y_test == 1)[0]
legit_idx = np.where(y_test == 0)[0]

key_features = ["V1", "V4", "V8", "V12"]  # identified via explainability module
key_idx = [features.index(f) for f in key_features]

rng = np.random.default_rng(42)

def evaluate_at_threshold(X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }

baseline = evaluate_at_threshold(X_test, y_test, threshold=0.5)
print("=== BASELINE (clean test set, threshold=0.5) ===")
print(baseline)

# ---------------------------------------------------------------
# Attack 1: bounded Gaussian perturbation on key features
# ---------------------------------------------------------------
attack_results = {"baseline": baseline}
for epsilon in [0.25, 0.5, 1.0, 1.5]:
    X_perturbed = X_test.copy()
    noise = rng.normal(0, epsilon, size=(len(X_test), len(key_idx)))
    for j, idx in enumerate(key_idx):
        X_perturbed[:, idx] = X_perturbed[:, idx] + noise[:, j]
    result = evaluate_at_threshold(X_perturbed, y_test, threshold=0.5)
    attack_results[f"gaussian_perturbation_eps_{epsilon}"] = result
    print(f"Gaussian perturbation (eps={epsilon}): {result}")

# ---------------------------------------------------------------
# Attack 2: mimicry attack -- move fraud transactions toward the
# legitimate centroid on the key discriminative features, by varying
# fractions (alpha) of the distance
# ---------------------------------------------------------------
legit_centroid = X_test[legit_idx][:, key_idx].mean(axis=0)

for alpha in [0.25, 0.5, 0.75, 1.0]:
    X_mimicry = X_test.copy()
    for j, idx in enumerate(key_idx):
        fraud_vals = X_mimicry[fraud_idx, idx]
        X_mimicry[fraud_idx, idx] = fraud_vals + alpha * (legit_centroid[j] - fraud_vals)
    result = evaluate_at_threshold(X_mimicry, y_test, threshold=0.5)
    attack_results[f"mimicry_alpha_{alpha}"] = result
    print(f"Mimicry attack (alpha={alpha}, {alpha*100:.0f}% shift toward legit centroid): {result}")

with open("results/adversarial_results.json", "w") as f:
    import json
    json.dump(attack_results, f, indent=2)

print("\nSaved: results/adversarial_results.json")
