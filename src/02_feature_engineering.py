"""
Feature engineering for the GATE (Graph-Augmented Temporal Ensemble) model.

Two feature families are engineered, corresponding to the two non-tabular
components of the hybrid architecture described in the white paper:

  (1) TEMPORAL / BEHAVIORAL features (LSTM-informed component):
      rolling velocity, time-since-last-transaction, deviation from account's
      own rolling mean/std -- these approximate what a sequence model (LSTM)
      learns implicitly, computed here explicitly as engineered features so
      they can run on standard ensemble classifiers in this environment.

  (2) GRAPH-THEORETIC features (GNN-informed component):
      degree, in/out-degree, PageRank, clustering coefficient, k-core number,
      community membership, and a custom "subgraph density asymmetry" score
      that flags the fan-in/fan-out layering topology characteristic of
      money-laundering rings. These approximate the node embeddings a trained
      Graph Neural Network (GCN/GAT) would learn, computed here via explicit
      graph algorithms (networkx) as a transparent, auditable substitute --
      important in its own right for the explainability goals of this project.
"""

import pandas as pd
import numpy as np
import networkx as nx
import json

df = pd.read_csv("data/transactions.csv")
G = nx.read_gexf("data/account_graph.gexf")
# gexf loads node ids as strings; normalize back to int-keyed graph
G = nx.relabel_nodes(G, {n: int(n) for n in G.nodes()})

with open("data/illicit_accounts.json") as f:
    illicit_accounts = set(json.load(f))

# ---------------------------------------------------------------
# (1) Temporal / behavioral features per transaction
# ---------------------------------------------------------------
df = df.sort_values(["AccountID", "Time"]).reset_index(drop=True)

df["time_since_last_txn"] = df.groupby("AccountID")["Time"].diff().fillna(999999)
df["txn_seq_in_account"] = df.groupby("AccountID").cumcount()

# rolling velocity: number of transactions by this account in preceding 3600s (1hr)
def rolling_velocity(group):
    times = group["Time"].values
    vel = np.zeros(len(times))
    for i in range(len(times)):
        window_start = times[i] - 3600
        vel[i] = np.sum((times[:i] >= window_start))
    return vel

df["velocity_1hr"] = 0.0
for acct_id, group in df.groupby("AccountID"):
    vel = rolling_velocity(group)
    df.loc[group.index, "velocity_1hr"] = vel

# deviation from the account's own rolling mean amount (z-score vs own history)
df["acct_running_mean"] = df.groupby("AccountID")["Amount"].transform(
    lambda s: s.shift().expanding().mean()
).fillna(df["Amount"].mean())
df["acct_running_std"] = df.groupby("AccountID")["Amount"].transform(
    lambda s: s.shift().expanding().std()
).fillna(df["Amount"].std()).replace(0, df["Amount"].std())
df["amount_zscore_vs_self"] = (df["Amount"] - df["acct_running_mean"]) / df["acct_running_std"]

# ---------------------------------------------------------------
# (2) Graph-theoretic features per account
# ---------------------------------------------------------------
degree = dict(G.degree())
in_degree = dict(G.in_degree())
out_degree = dict(G.out_degree())
pagerank = nx.pagerank(G, weight="weight")

# clustering coefficient requires an undirected view
G_undirected = G.to_undirected()
clustering = nx.clustering(G_undirected)

# k-core number (needs simple graph, no self loops)
G_simple = nx.Graph(G_undirected)
G_simple.remove_edges_from(nx.selfloop_edges(G_simple))
core_number = nx.core_number(G_simple)

# community detection (greedy modularity) -- unsupervised graph clustering
communities = nx.algorithms.community.greedy_modularity_communities(G_undirected, weight="weight")
community_map = {}
community_internal_density = {}
for idx, comm in enumerate(communities):
    comm_list = list(comm)
    sub = G_undirected.subgraph(comm_list)
    n = sub.number_of_nodes()
    possible_edges = n * (n - 1) / 2 if n > 1 else 1
    density = sub.number_of_edges() / possible_edges
    for node in comm_list:
        community_map[node] = idx
        community_internal_density[node] = density

# custom "subgraph density asymmetry" score: ratio of a node's local clustering
# density to the network-wide average, weighted by in/out flow imbalance --
# designed to flag the fan-in/fan-out layering signature of laundering rings
avg_clustering = np.mean(list(clustering.values())) if clustering else 1e-6
graph_features = []
for node in G.nodes():
    indeg = in_degree.get(node, 0)
    outdeg = out_degree.get(node, 0)
    flow_imbalance = abs(indeg - outdeg) / (indeg + outdeg + 1)
    density_ratio = (clustering.get(node, 0) + 1e-6) / (avg_clustering + 1e-6)
    density_asymmetry_score = density_ratio * (1 + flow_imbalance) * \
        (community_internal_density.get(node, 0) + 0.01)
    graph_features.append({
        "AccountID": node,
        "degree": degree.get(node, 0),
        "in_degree": indeg,
        "out_degree": outdeg,
        "pagerank": pagerank.get(node, 0),
        "clustering_coef": clustering.get(node, 0),
        "core_number": core_number.get(node, 0),
        "community_id": community_map.get(node, -1),
        "community_density": community_internal_density.get(node, 0),
        "flow_imbalance": flow_imbalance,
        "subgraph_density_asymmetry": density_asymmetry_score,
        "is_illicit_ring_member": int(node in illicit_accounts),
    })

graph_df = pd.DataFrame(graph_features)
graph_df.to_csv("data/account_graph_features.csv", index=False)

# ---------------------------------------------------------------
# Merge: transaction-level table + account-level graph features
# ---------------------------------------------------------------
merged = df.merge(graph_df, on="AccountID", how="left")
merged = merged.fillna(0)
merged.to_csv("data/model_ready_dataset.csv", index=False)

print(f"Feature-engineered dataset: {merged.shape[0]:,} rows x {merged.shape[1]} columns")
print(f"Graph features computed for {len(graph_df):,} accounts across "
      f"{len(communities)} detected communities")
print("Saved: data/account_graph_features.csv, data/model_ready_dataset.csv")
