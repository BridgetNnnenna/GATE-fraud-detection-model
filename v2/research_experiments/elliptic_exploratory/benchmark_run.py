from pathlib import Path
import sys
sys.path.insert(0,'/mnt/data/GATE_Elliptic_Benchmark')
import benchmark
import networkx as nx
import pandas as pd
import numpy as np

def graph_features(f,ed):
    lookup=f.set_index('txId').time_step.to_dict()
    ed=ed[ed.txId1.isin(lookup)&ed.txId2.isin(lookup)].copy()
    ed['ts']=np.maximum(ed.txId1.map(lookup),ed.txId2.map(lookup))
    grouped={t:list(x[['txId1','txId2']].itertuples(index=False,name=None)) for t,x in ed.groupby('ts')}
    parent={}; sz={}; edge_count={}
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]; a=parent[a]
        return a
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra==rb:
            edge_count[ra]+=1;return
        if sz[ra]<sz[rb]:ra,rb=rb,ra
        parent[rb]=ra;sz[ra]+=sz[rb];edge_count[ra]+=edge_count[rb]+1
    dg=nx.DiGraph();rows=[]
    for t,x in f.groupby('time_step',sort=True):
        ids=x.txId.tolist()
        for v in ids:parent[v]=v;sz[v]=1;edge_count[v]=0
        dg.add_nodes_from(ids)
        edges=grouped.get(t,[])
        for u,v in edges:
            if not dg.has_edge(u,v):union(u,v)
        dg.add_edges_from(edges)
        # The score uses current-step edges and is retrospective, not transaction-arrival predictive.
        ug=dg.to_undirected(as_view=True)
        clusters=nx.clustering(ug,nodes=ids)
        for tx in ids:
            indeg=dg.in_degree(tx);outdeg=dg.out_degree(tx);deg=indeg+outdeg
            rt=find(tx);size=sz[rt]; den=2*edge_count[rt]/(size*(size-1)) if size>1 else 0.
            imb=abs(indeg-outdeg)/(deg+1)
            rows.append((tx,indeg,outdeg,deg,size,den,clusters[tx],clusters[tx]*(1+imb)*den))
        print('time_step',t,'done',len(rows),flush=True)
    out=pd.DataFrame(rows,columns=['txId','in_degree','out_degree','degree','component_size','component_density','clustering','sdas_proxy'])
    out.to_pickle('/mnt/data/GATE_Elliptic_Executed/graph_features.pkl')
    return out
benchmark.graph_features=graph_features
benchmark.main()
