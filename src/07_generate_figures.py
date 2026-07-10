import json
import pickle
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
})

with open("results/full_results.json") as f:
    results = json.load(f)

MODEL_COLORS = {
    "A_Tabular_Baseline (Logistic Regression)": "#9CA3AF",
    "B_Tabular_Baseline (Random Forest)": "#60A5FA",
    "C_Tabular+Temporal (Gradient Boosting)": "#34D399",
    "D_GATE_Hybrid (Tabular+Temporal+Graph, stacked ensemble)": "#DC2626",
}
SHORT_NAMES = {
    "A_Tabular_Baseline (Logistic Regression)": "Logistic Regression (tabular only)",
    "B_Tabular_Baseline (Random Forest)": "Random Forest (tabular only)",
    "C_Tabular+Temporal (Gradient Boosting)": "Gradient Boosting (tabular+temporal)",
    "D_GATE_Hybrid (Tabular+Temporal+Graph, stacked ensemble)": "GATE Hybrid (tabular+temporal+graph)",
}

# ---------------------------------------------------------------
# Figure 1: ROC curves comparison
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
for name, r in results.items():
    fpr = r["roc_curve"]["fpr"]
    tpr = r["roc_curve"]["tpr"]
    auc = r["roc_auc"]
    lw = 2.8 if "GATE" in name else 1.6
    ax.plot(fpr, tpr, label=f"{SHORT_NAMES[name]} (AUC={auc:.3f})",
            color=MODEL_COLORS[name], linewidth=lw)
ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Random baseline")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves: GATE Hybrid Model vs. Baselines\n(temporal holdout test set)")
ax.legend(loc="lower right", fontsize=8.5)
plt.tight_layout()
plt.savefig("figures/fig1_roc_curves.png")
plt.close()

# ---------------------------------------------------------------
# Figure 2: Precision-Recall curves comparison
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
for name, r in results.items():
    prec = r["pr_curve"]["precision"]
    rec = r["pr_curve"]["recall"]
    pr_auc = r["pr_auc"]
    lw = 2.8 if "GATE" in name else 1.6
    ax.plot(rec, prec, label=f"{SHORT_NAMES[name]} (PR-AUC={pr_auc:.3f})",
            color=MODEL_COLORS[name], linewidth=lw)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves: GATE Hybrid Model vs. Baselines\n(fraud prevalence = 1.2%)")
ax.legend(loc="upper right", fontsize=8.5)
plt.tight_layout()
plt.savefig("figures/fig2_pr_curves.png")
plt.close()

# ---------------------------------------------------------------
# Figure 3: Threshold sweep for GATE model
# ---------------------------------------------------------------
thresh_df = pd.read_csv("results/gate_threshold_sweep.csv")
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(thresh_df["threshold"], thresh_df["precision"], label="Precision", color="#2563EB", linewidth=2)
ax.plot(thresh_df["threshold"], thresh_df["recall"], label="Recall", color="#DC2626", linewidth=2)
ax.plot(thresh_df["threshold"], thresh_df["f1"], label="F1", color="#059669", linewidth=2.5, linestyle="--")
best_f1_idx = thresh_df["f1"].idxmax()
ax.axvline(thresh_df.loc[best_f1_idx, "threshold"], color="gray", linestyle=":", linewidth=1.5)
ax.annotate(f"F1-optimal\nthreshold={thresh_df.loc[best_f1_idx,'threshold']:.2f}",
            xy=(thresh_df.loc[best_f1_idx, "threshold"], thresh_df.loc[best_f1_idx, "f1"]),
            xytext=(thresh_df.loc[best_f1_idx, "threshold"] - 0.35, 0.55),
            fontsize=9, arrowprops=dict(arrowstyle="->", color="gray"))
ax.set_xlabel("Decision Threshold")
ax.set_ylabel("Score")
ax.set_title("GATE Model: Operating-Point Selection\n(Precision / Recall / F1 vs. Decision Threshold)")
ax.legend(loc="center left")
plt.tight_layout()
plt.savefig("figures/fig3_threshold_sweep.png")
plt.close()

# ---------------------------------------------------------------
# Figure 4: Graph visualization -- laundering ring vs normal subgraph
# ---------------------------------------------------------------
G = nx.read_gexf("data/account_graph.gexf")
G = nx.relabel_nodes(G, {n: int(n) for n in G.nodes()})
with open("data/rings.json") as f:
    rings = json.load(f)
with open("data/illicit_accounts.json") as f:
    illicit_accounts = set(json.load(f))

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# Left: one laundering ring subgraph (fan-in/fan-out layering structure)
ring = rings[0]
ring_extra = rings[1] if len(rings) > 1 else []
ring_nodes = set(ring) | set(ring_extra)
sub = G.subgraph(ring_nodes).copy()
pos = nx.spring_layout(sub, seed=7, k=0.9)
node_colors = ["#DC2626" if n in illicit_accounts else "#9CA3AF" for n in sub.nodes()]
nx.draw_networkx_nodes(sub, pos, ax=axes[0], node_color=node_colors, node_size=260, edgecolors="black", linewidths=0.5)
nx.draw_networkx_edges(sub, pos, ax=axes[0], edge_color="#B91C1C", alpha=0.55, arrows=True, arrowsize=8, width=1.2)
axes[0].set_title("Detected Layering / Fan-In-Fan-Out\nStructure (Laundering Ring)", fontsize=11)
axes[0].axis("off")

# Right: a random comparable-size normal subgraph
all_nodes = list(G.nodes())
rng = np.random.default_rng(11)
normal_seed_nodes = rng.choice([n for n in all_nodes if n not in illicit_accounts],
                                size=min(20, len(all_nodes)), replace=False)
normal_sub_nodes = set(normal_seed_nodes)
for n in normal_seed_nodes:
    normal_sub_nodes.update(list(G.successors(n))[:2])
sub2 = G.subgraph(normal_sub_nodes).copy()
pos2 = nx.spring_layout(sub2, seed=3, k=0.9)
nx.draw_networkx_nodes(sub2, pos2, ax=axes[1], node_color="#60A5FA", node_size=180, edgecolors="black", linewidths=0.5)
nx.draw_networkx_edges(sub2, pos2, ax=axes[1], edge_color="#3B82F6", alpha=0.35, arrows=True, arrowsize=6, width=0.8)
axes[1].set_title("Comparable-Size Normal\nTransaction Subgraph", fontsize=11)
axes[1].axis("off")

plt.suptitle("Graph Topology: Laundering Ring vs. Normal Activity\n"
             "(red = accounts embedded in synthetic laundering ring)", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig4_graph_topology.png")
plt.close()

# ---------------------------------------------------------------
# Figure 5: Explainability -- permutation importance + exact Shapley values
# ---------------------------------------------------------------
perm_df = pd.read_csv("results/permutation_importance.csv").head(10)
mean_shap = pd.read_csv("results/mean_abs_shapley.csv", index_col=0)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
axes[0].barh(perm_df["feature"][::-1], perm_df["importance_mean"][::-1], color="#2563EB")
axes[0].set_xlabel("Permutation Importance (ROC-AUC drop)")
axes[0].set_title("Global Feature Importance\n(Permutation Importance)")

mean_shap_sorted = mean_shap.sort_values("mean_abs_shapley")
axes[1].barh(mean_shap_sorted.index, mean_shap_sorted["mean_abs_shapley"], color="#DC2626")
axes[1].set_xlabel("Mean |Exact Shapley Value|")
axes[1].set_title("Feature Attribution\n(Exact Shapley Values, sampled transactions)")

plt.suptitle("GATE Model Explainability: Cross-Validated Feature Attribution", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig5_explainability.png")
plt.close()

# ---------------------------------------------------------------
# Figure 6: Adversarial robustness
# ---------------------------------------------------------------
with open("results/adversarial_results.json") as f:
    adv = json.load(f)

gaussian_eps = [0.25, 0.5, 1.0, 1.5]
gaussian_recall = [adv[f"gaussian_perturbation_eps_{e}"]["recall"] for e in gaussian_eps]
gaussian_precision = [adv[f"gaussian_perturbation_eps_{e}"]["precision"] for e in gaussian_eps]

mimicry_alpha = [0.25, 0.5, 0.75, 1.0]
mimicry_recall = [adv[f"mimicry_alpha_{a}"]["recall"] for a in mimicry_alpha]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
axes[0].plot([0] + gaussian_eps, [adv["baseline"]["recall"]] + gaussian_recall, "o-", color="#DC2626", label="Recall")
axes[0].plot([0] + gaussian_eps, [adv["baseline"]["precision"]] + gaussian_precision, "o-", color="#2563EB", label="Precision")
axes[0].set_xlabel("Perturbation magnitude (epsilon)")
axes[0].set_ylabel("Score")
axes[0].set_title("Random Feature Perturbation\n(Robustness Check)")
axes[0].legend()

axes[1].plot([0] + mimicry_alpha, [adv["baseline"]["recall"]] + mimicry_recall, "o-", color="#DC2626")
axes[1].set_xlabel("Mimicry shift toward legitimate centroid (alpha)")
axes[1].set_ylabel("Recall")
axes[1].set_title("Targeted Mimicry Attack\n(Recall Degradation)")
axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1)

plt.suptitle("Adversarial Robustness Testing: GATE Model Under Attack Simulation", fontsize=12)
plt.tight_layout()
plt.savefig("figures/fig6_adversarial_robustness.png")
plt.close()

print("Saved 6 figures to figures/")
import os
for f in sorted(os.listdir("figures")):
    print(" -", f)
