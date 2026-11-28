"""Paired uncertainty analysis on PRE-SPECIFIED three matched 40-iteration configurations.
Eight time steps in test set => temporal-bootstrap intervals exploratory, NOT formal validation.
"""
from pathlib import Path
import zipfile,json,time
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
P=Path(__file__).resolve().parent
with zipfile.ZipFile(P.parent/'archive.zip') as z:
 with z.open(next(n for n in z.namelist() if 'classes' in n)) as h:c=pd.read_csv(h,dtype={'txId':str,'class':str})
 with z.open(next(n for n in z.namelist() if 'features' in n)) as h:f=pd.read_csv(h,header=None,dtype={0:str,1:'int16'})
f=f.rename(columns={0:'txId',1:'step'});g=pd.read_pickle(P/'graph_features.pkl');g.txId=g.txId.astype(str)
s=pd.read_pickle(P/'GATE_Elliptic_SDAS_Original'/'sdas_louvain_features.pkl');s.txId=s.txId.astype(str)
f=f.merge(c,on='txId',validate='one_to_one').merge(g,on='txId',validate='one_to_one').merge(s[['txId','sdas_louvain']],on='txId',validate='one_to_one');f=f[f['class'].isin(['1','2'])].copy()
y=(f['class']=='1').to_numpy().astype('int8');step=f.step.to_numpy();train=step<=34;test=step>=42
base=list(range(2,167));graph=['in_degree','out_degree','degree','component_size','component_density','clustering']
configs={'baseline_165':base,'baseline_plus_graph':base+graph,'baseline_plus_sdas':base+['sdas_louvain']}
scores={}
for title,cols in configs.items():
 X=f[cols].to_numpy(dtype='float32')
 m=HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,l2_regularization=1,random_state=42)
 m.fit(X[train],y[train]);scores[title]=m.predict_proba(X[test])[:,1]
 print(title,average_precision_score(y[test],scores[title]),flush=True)
yt=y[test];st=step[test];rnd=np.random.default_rng(20261022)
# Resample entire time steps so within-step network dependence isn't ignored; just 8 steps in test, very uncertain.
steps=np.unique(st); arrs={k:[] for k in ['graph_minus_base','sdas_minus_base']}
for b in range(1000):
 chunks=rnd.choice(steps,size=len(steps),replace=True)
 idx=np.concatenate([np.flatnonzero(st==t) for t in chunks])
 labels=yt[idx]
 if labels.min()==labels.max():continue
 ap0=average_precision_score(labels,scores['baseline_165'][idx])
 for name,key in [('baseline_plus_graph','graph_minus_base'),('baseline_plus_sdas','sdas_minus_base')]:
  arrs[key].append(float(average_precision_score(labels,scores[name][idx])-ap0))
results={}
for name,key in [('baseline_plus_graph','graph_minus_base'),('baseline_plus_sdas','sdas_minus_base')]:
 delta=float(average_precision_score(yt,scores[name])-average_precision_score(yt,scores['baseline_165']))
 results[key]={'observed_delta_ap':delta,'bootstrap_interval_95_percent':[float(v) for v in np.quantile(arrs[key],[0.025,0.975])],'bootstrap_iterations':len(arrs[key])}
print('bootstrap',results,flush=True)
# Ranking diagnostic at fixed test-set capacity; not decision threshold selected in advance.
operational={}
for k,v in scores.items():
 vals={}
 for frac in [0.01,0.02,0.05]:
  n=max(1,int(np.ceil(frac*len(yt)))); selected=np.argpartition(-v,n-1)[:n]; vals[str(frac)]={'alerts':n,'precision':float(yt[selected].mean()),'recall':float(yt[selected].sum()/yt.sum())}
 operational[k]=vals
(P/'paired_uncertainty.json').write_text(json.dumps({'date':'2026-10-22','test_steps':steps.tolist(),'bootstrap':'Resampling time steps with replacement; only eight steps, very exploratory','results':results,'ranked_alerts_on_test':operational,'warning':'Current-step graph / SDAS derived from full within-step network; no real-time prediction claims. Capacity rankings use test-set global sorting, not prospective operational thresholds.'},indent=2))
print('operational',operational,flush=True)
