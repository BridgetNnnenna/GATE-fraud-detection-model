"""Research-only graph-score experiment. Uses no labels to construct graph features.
All graph snapshots precede the scored transaction block; snapshot age <= 5000 events.
New synthetic benchmark: NOT an audit-confirmed reproduction of original GATE paper.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,f1_score
ROOT=Path(__file__).parent; OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
seed=int(sys.argv[1]) if len(sys.argv)>1 else 42
rng=np.random.default_rng(seed); n=25000;accounts=2500;fraud_n=300
ring_nodes=np.arange(144).reshape(12,12)
time=np.sort(rng.uniform(0,30*86400,n)); y=np.zeros(n,dtype=int);y[rng.choice(n,fraud_n,replace=False)]=1
source=rng.integers(0,accounts,n);target=rng.integers(0,accounts,n)
for k,i in enumerate(np.where(y==1)[0]):
    ring=ring_nodes[int(rng.integers(0,12))];source[i]=ring[k%12];target[i]=ring[(k+1)%12]
amount=rng.lognormal(3.2,1.0,n);amount[y==1]*=rng.lognormal(.55,.7,fraud_n)
V=rng.normal(0,1,(n,14)); V[y==1,0]+=rng.normal(1.4,1, fraud_n);V[y==1,3]+=rng.normal(-1.3,1,fraud_n)
# At each graph snapshot, use only edges from transactions with index strictly smaller than block start.
# Source-only graph statistics; label-independent graph construction.
G=nx.DiGraph();G.add_nodes_from(range(accounts));snapshot_every=5000
snapshot_features=np.zeros((n,6),dtype=np.float32)
for start in range(0,n,snapshot_every):
    if start:
        for j in range(start-snapshot_every,start):
            s,t=int(source[j]),int(target[j]);
            if s!=t:G.add_edge(s,t)
    U=G.to_undirected()
    cluster=nx.clustering(U)
    mean_clustering=float(np.mean(list(cluster.values())))
    comm=nx.community.louvain_communities(U,weight=None,seed=42)
    density={}
    for c in comm:
        node_count=len(c); val=nx.density(U.subgraph(c)) if node_count>1 else 0.
        for node in c:density[node]=val
    feats=np.zeros((accounts,6),dtype=np.float32)
    for node in range(accounts):
        ind=G.in_degree(node);out=G.out_degree(node)
        imb=abs(ind-out)/(ind+out+1)
        cl=cluster[node];den=density.get(node,0.)
        score=(cl+1e-6)/(mean_clustering+1e-6)*(1+imb)*(den+0.01)
        feats[node]=[ind,out,cl,den,imb,score]
    snapshot_features[start:start+snapshot_every]=feats[source[start:start+snapshot_every]]
    print('snapshot',start,'avg clustering',round(mean_clustering,4),flush=True)
base=np.column_stack([amount,V]); X=pd.DataFrame(np.column_stack([base,snapshot_features]), columns=['Amount']+[f'V{i+1}' for i in range(14)]+['src_in_degree','src_out_degree','src_clustering','src_community_density','src_degree_imbalance','src_SDAS'])
sets={
  'tabular':list(X.columns[:15]),
  'tabular_plus_graph_primitives':list(X.columns[:20]),
  'tabular_plus_SDAS':list(X.columns[:15])+['src_SDAS'],
  'tabular_plus_primitives_and_SDAS':list(X.columns)
}
train=int(.6*n);valid=int(.8*n); results={}
for label, features in sets.items():
    m=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,learning_rate=.07,l2_regularization=1,random_state=42)
    m.fit(X.iloc[:train][features],y[:train]); v=m.predict_proba(X.iloc[train:valid][features])[:,1]; p=m.predict_proba(X.iloc[valid:][features])[:,1]
    thresholds=np.arange(.05,.951,.025); fs=[f1_score(y[train:valid],v>=t,zero_division=0) for t in thresholds]; threshold=float(thresholds[int(np.argmax(fs))]); pred=p>=threshold
    # fixed alert budget top 1% of test transactions, prevents threshold-induced comparisons
    k=max(1,int(np.ceil(len(p)*.01)));rank=np.argsort(p)[::-1][:k]
    results[label]={'features':len(features),'ROC_AUC':float(roc_auc_score(y[valid:],p)),'PR_AUC':float(average_precision_score(y[valid:],p)),'threshold_from_validation':threshold,'test_F1':float(f1_score(y[valid:],pred,zero_division=0)),'precision_at_top_1pct':float(np.mean(y[valid:][rank])),'recall_at_top_1pct':float(np.sum(y[valid:][rank])/sum(y[valid:]))}
report={'seed':seed,'method':'Optimized benchmark: Louvain modularity communities (seed 42) replacing slow greedy-modularity algorithm; prior-only graph snapshots every 5000 transactions; simplified original-inspired SDAS; no transaction labels in graph features; matched learner; 60/20/20 chronological split','caution':'NOT production validation; benchmark synthetic fraud graph patterns are engineered; community topology snapshots delayed; original full static model is not reproduced','results':results}
(OUT/f'v2_graph_score_seed_{seed}.json').write_text(json.dumps(report,indent=2));pd.DataFrame(results).T.to_csv(OUT/f'v2_graph_score_seed_{seed}.csv')
print(json.dumps(report,indent=2))
