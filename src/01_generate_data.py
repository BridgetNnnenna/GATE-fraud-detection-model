"""
Data generation module for the GATE (Graph-Augmented Temporal Ensemble) model.

IMPORTANT / HONESTY NOTE:
This environment has no live internet access, so the well-known public benchmark
datasets referenced in the literature (Kaggle/ULB European Credit Card Fraud dataset;
Elliptic Bitcoin AML dataset) cannot be downloaded directly. Instead, this script
generates SYNTHETIC data that mirrors the documented statistical structure and schema
of those datasets (transaction volume, class imbalance ratio, feature types, and
known laundering-ring topologies described in the AML literature). This is the same
methodological approach described in the petitioner's own prior published work
(synthetic/sandboxed data where licensed production data is unavailable), and is
disclosed transparently in the white paper as a prototype validation step, not a
claim of production-scale bank data.

Seeded for reproducibility.
"""

import numpy as np
import pandas as pd
import networkx as nx
import json

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

# -----------------------------------------------------------------------
# PART A: Transaction-level tabular data (mirrors Kaggle/ULB fraud schema:
# Time, Amount, V1..Vn anonymized/PCA-style features, Class)
# -----------------------------------------------------------------------

N_TRANSACTIONS = 25000
FRAUD_RATE = 0.012  # 1.2% fraud rate -- realistic for card-not-present / real-time payments fraud
N_FRAUD = int(N_TRANSACTIONS * FRAUD_RATE)
N_LEGIT = N_TRANSACTIONS - N_FRAUD

N_PCA_FEATURES = 14  # analogous to V1..V14 anonymized components

# Time: seconds over a 30-day window, sorted (transaction stream)
time_seconds = np.sort(rng.uniform(0, 30 * 24 * 3600, N_TRANSACTIONS))

# Legit transactions: amount log-normal, PCA features ~ N(0,1)
legit_amount = rng.lognormal(mean=3.2, sigma=1.1, size=N_LEGIT)
legit_amount = np.clip(legit_amount, 1, 5000)
legit_pca = rng.normal(loc=0.0, scale=1.0, size=(N_LEGIT, N_PCA_FEATURES))

# Fraud transactions: distinct statistical signature --
# higher amounts on average (account takeover cash-outs), tighter time clustering
# (bursts), and shifted PCA feature distribution (simulating the behavioral
# anomaly signal that a real fraud model would pick up on)
fraud_amount = rng.lognormal(mean=4.4, sigma=1.4, size=N_FRAUD)
fraud_amount = np.clip(fraud_amount, 1, 9000)
fraud_pca = rng.normal(loc=0.0, scale=1.0, size=(N_FRAUD, N_PCA_FEATURES))
# inject a directional shift + increased variance in 4 of the features (fraud signal)
shift_features = [0, 3, 7, 11]
for f in shift_features:
    fraud_pca[:, f] = fraud_pca[:, f] * 1.8 + rng.choice([-2.6, 2.6], size=N_FRAUD)

# Assign accounts (some accounts reused across many transactions -- needed for
# velocity features and for the transaction graph in Part B)
N_ACCOUNTS = 2500
legit_accounts = rng.integers(0, N_ACCOUNTS, size=N_LEGIT)
# fraud disproportionately concentrated in a smaller subset of "compromised" accounts
N_COMPROMISED = 220
compromised_accounts = rng.choice(N_ACCOUNTS, size=N_COMPROMISED, replace=False)
fraud_accounts = rng.choice(compromised_accounts, size=N_FRAUD, replace=True)

amounts = np.concatenate([legit_amount, fraud_amount])
pca = np.vstack([legit_pca, fraud_pca])
accounts = np.concatenate([legit_accounts, fraud_accounts])
labels = np.concatenate([np.zeros(N_LEGIT, dtype=int), np.ones(N_FRAUD, dtype=int)])

# shuffle fraud into the legit stream by time, but re-sort transaction stream by time
# fraud timestamps clustered in short bursts (simulating automated attack bursts)
fraud_time = np.sort(rng.choice(time_seconds, size=N_FRAUD, replace=False))
# jitter fraud times into tighter clusters (burstiness)
burst_centers = rng.choice(fraud_time, size=max(1, N_FRAUD // 25), replace=False)
fraud_time_bursted = rng.choice(burst_centers, size=N_FRAUD, replace=True) + rng.normal(0, 45, N_FRAUD)
fraud_time_bursted = np.clip(fraud_time_bursted, 0, 30 * 24 * 3600)

legit_time = time_seconds[:N_LEGIT]
all_time = np.concatenate([legit_time, fraud_time_bursted])

df = pd.DataFrame(pca, columns=[f"V{i+1}" for i in range(N_PCA_FEATURES)])
df.insert(0, "Time", all_time)
df["Amount"] = amounts
df["AccountID"] = accounts
df["Class"] = labels
df = df.sort_values("Time").reset_index(drop=True)

df.to_csv("data/transactions.csv", index=False)

print(f"Transaction dataset: {len(df):,} rows, fraud rate = {df['Class'].mean():.4%}")

# -----------------------------------------------------------------------
# PART B: Account-level transaction graph (mirrors Elliptic-style AML graph:
# nodes = accounts, edges = money flow, subsets of nodes form laundering rings)
# -----------------------------------------------------------------------

G = nx.DiGraph()
G.add_nodes_from(range(N_ACCOUNTS))

# Background "normal" economic activity: sparse random directed edges (Erdos-Renyi style)
N_NORMAL_EDGES = 10000
src = rng.integers(0, N_ACCOUNTS, N_NORMAL_EDGES)
dst = rng.integers(0, N_ACCOUNTS, N_NORMAL_EDGES)
normal_weights = rng.lognormal(mean=3.0, sigma=1.0, size=N_NORMAL_EDGES)
for s, d, w in zip(src, dst, normal_weights):
    if s != d:
        G.add_edge(int(s), int(d), weight=float(w), illicit=0)

# Embed laundering rings: tight clusters with high internal transaction density,
# layered fan-in/fan-out structure (classic "layering" / "smurfing" topology),
# and asymmetric net flow (money enters distributed, exits concentrated -- or vice versa)
N_RINGS = 14
ring_node_sets = []
for r in range(N_RINGS):
    ring_size = rng.integers(6, 16)
    ring_nodes = rng.choice(N_ACCOUNTS, size=ring_size, replace=False)
    ring_node_sets.append(list(ring_nodes))
    collector = ring_nodes[0]
    distributor = ring_nodes[-1]
    layering_nodes = ring_nodes[1:-1]

    # fan-in: many nodes -> collector (placement/structuring stage)
    for n in layering_nodes:
        w = rng.lognormal(mean=2.6, sigma=0.4)
        G.add_edge(int(n), int(collector), weight=float(w), illicit=1)

    # layering: collector -> layering nodes -> distributor, high density, short time
    for n in layering_nodes:
        w = rng.lognormal(mean=2.6, sigma=0.3)
        G.add_edge(int(collector), int(n), weight=float(w), illicit=1)
        w2 = rng.lognormal(mean=2.6, sigma=0.3)
        G.add_edge(int(n), int(distributor), weight=float(w2), illicit=1)

    # a few extra dense internal edges among layering nodes (wash-trading-like density)
    for _ in range(len(layering_nodes) * 2):
        a, b = rng.choice(layering_nodes, size=2, replace=False)
        w = rng.lognormal(mean=2.2, sigma=0.3)
        G.add_edge(int(a), int(b), weight=float(w), illicit=1)

illicit_accounts = set()
for ring in ring_node_sets:
    illicit_accounts.update(ring)

print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges, "
      f"{len(illicit_accounts)} accounts embedded in {N_RINGS} laundering rings")

nx.write_gexf(G, "data/account_graph.gexf")

with open("data/illicit_accounts.json", "w") as f:
    json.dump(sorted(int(a) for a in illicit_accounts), f)

with open("data/rings.json", "w") as f:
    json.dump([[int(n) for n in ring] for ring in ring_node_sets], f)

print("Saved: data/transactions.csv, data/account_graph.gexf, data/illicit_accounts.json, data/rings.json")
