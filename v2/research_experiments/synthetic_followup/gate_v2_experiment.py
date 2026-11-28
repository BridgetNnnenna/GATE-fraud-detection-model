"""GATE V2: NEW SYNTHETIC benchmark (not a reproduction of V1 scores).
Every feature for transaction t is computed before the transaction is added to history.
This simplified benchmark intentionally does NOT implement the V1 global graph score.
"""
import json
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score

OUT=Path(__file__).parent/'results'; OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(42)
n=25000; accounts=2500; fraud_n=300
# Legitimate transfers have varying accounts; illicit flows occupy 12 repeat-connected clusters.
ring_nodes=np.arange(0,144).reshape(12,12)
time=np.sort(rng.uniform(0,30*86400,n))
y=np.zeros(n,dtype=int)
# Fraud can occur throughout time, unlike V1's timestamp construction.
y[rng.choice(n,size=fraud_n,replace=False)]=1
source=rng.integers(0,accounts,size=n); target=rng.integers(0,accounts,size=n)
fraud_idxs=np.where(y==1)[0]
for k,i in enumerate(fraud_idxs):
    ring=ring_nodes[int(rng.integers(0,len(ring_nodes)))]; source[i]=ring[k%len(ring)]; target[i]=ring[(k+1)%len(ring)]
amount=rng.lognormal(3.2,1.0,n)
amount[y==1]*=rng.lognormal(0.55,0.7, fraud_n)
V=rng.normal(0,1,(n,14))
# Signals injected into synthetic labels; results are not claims of real-bank generalization.
V[y==1,0]+=rng.normal(1.4,1.0,fraud_n)
V[y==1,3]+=rng.normal(-1.3,1.0,fraud_n)
rows=[]; seen_src=[0]*accounts; in_deg=[0]*accounts; out_deg=[0]*accounts
in_flow=[0.0]*accounts; out_flow=[0.0]*accounts
history=[deque() for _ in range(accounts)]; sum_amount=[0.]*accounts; sumsq_amount=[0.]*accounts
# streaming features: no future transactions or target labels are consulted
for i in range(n):
    s=int(source[i]); t=int(target[i]); tm=float(time[i]); a=float(amount[i]); hist=history[s]
    while hist and tm-hist[0]>3600: hist.popleft()
    count=seen_src[s]; mean=sum_amount[s]/count if count else 0
    variance=max(sumsq_amount[s]/count-mean**2,0) if count>1 else 0
    z=(a-mean)/max(variance**0.5,1) if count>1 else 0
    imbalance=abs(in_flow[s]-out_flow[s])/(in_flow[s]+out_flow[s]+1)
    rows.append([a,*V[i],count,len(hist),z,in_deg[s],out_deg[s],in_deg[t],out_deg[t],imbalance])
    # Only after feature extraction do we update the directed transaction graph summary.
    seen_src[s]+=1; hist.append(tm); sum_amount[s]+=a; sumsq_amount[s]+=a*a
    out_deg[s]+=1; in_deg[t]+=1; out_flow[s]+=a; in_flow[t]+=a
cols=['Amount']+[f'V{k+1}' for k in range(14)]+['past_txn_count','velocity_1h','amount_history_z','src_in_degree','src_out_degree','dst_in_degree','dst_out_degree','src_flow_imbalance']
X=pd.DataFrame(rows,columns=cols)
# Strict chronological train/validation/test, no threshold tuning on test.
train=int(n*0.6); valid=int(n*0.8)
sets={'tabular':cols[:15], 'tabular_temporal':cols[:18], 'tabular_graph':cols[:15]+cols[18:], 'combined':cols}
results={}; predictions={}
for label,fs in sets.items():
    model=HistGradientBoostingClassifier(max_iter=110,max_leaf_nodes=15,learning_rate=0.07,l2_regularization=1.0,random_state=42)
    model.fit(X.loc[:train-1,fs],y[:train]); val_prob=model.predict_proba(X.loc[train:valid-1,fs])[:,1]
    thresholds=np.arange(0.05,0.96,0.025)
    f1s=[f1_score(y[train:valid],val_prob>=th,zero_division=0) for th in thresholds]
    threshold=float(thresholds[int(np.argmax(f1s))])
    p=model.predict_proba(X.loc[valid:,fs])[:,1]; pred=p>=threshold
    results[label]={'features':len(fs),'validation_chosen_threshold':round(threshold,4),'test_roc_auc':float(roc_auc_score(y[valid:],p)),'test_pr_auc':float(average_precision_score(y[valid:],p)),'test_precision':float(precision_score(y[valid:],pred,zero_division=0)),'test_recall':float(recall_score(y[valid:],pred,zero_division=0)),'test_f1':float(f1_score(y[valid:],pred,zero_division=0)),'test_alerts':int(pred.sum())}
    predictions[label]=p
report={'purpose':'Illustrative new synthetic V2 benchmark, NOT a reproduction of the V1 results or a production readiness claim','dataset':{'rows':n,'fraud_count':fraud_n,'accounts':accounts,'split_train':train,'split_validation':valid-train,'split_test':n-valid,'test_fraud_count':int(y[valid:].sum())},'method':'Fixed random seed; causal streaming temporal and directed-graph summary features (prior events only); identical estimator across four ablations; thresholds selected only on validation period. Note: simulated ring structure and labels simplify reality.','results':results}
(OUT/'v2_results.json').write_text(json.dumps(report,indent=2))
pd.DataFrame(results).T.to_csv(OUT/'v2_ablation_results.csv')
print(json.dumps(report,indent=2))
