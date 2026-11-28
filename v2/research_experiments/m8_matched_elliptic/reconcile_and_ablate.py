"""Independent, retrospective Elliptic matched ablation. Original research files unmodified."""
from pathlib import Path
import zipfile,time,json,platform
import numpy as np,pandas as pd,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score,roc_auc_score
P=Path(__file__).resolve().parent; start=time.time()
with zipfile.ZipFile(P.parent/'archive.zip') as z:
  def name(s):return next(i for i in z.namelist() if s in i)
  with z.open(name('classes')) as h: labels=pd.read_csv(h,dtype={'txId':str,'class':str})
  with z.open(name('features')) as h: f=pd.read_csv(h,header=None,dtype={0:str,1:'int16'})
f=f.rename(columns={0:'txId',1:'step'}); g=pd.read_pickle(P/'graph_features.pkl');g.txId=g.txId.astype(str)
s=pd.read_pickle(P/'GATE_Elliptic_SDAS_Original'/'sdas_louvain_features.pkl');s.txId=s.txId.astype(str)
assert len(f)==len(g)==len(s)==203769
f=f.merge(labels,on='txId',validate='one_to_one').merge(g,on='txId',validate='one_to_one').merge(s[['txId','sdas_louvain']],on='txId',validate='one_to_one')
f=f[f['class'].isin(['1','2'])].copy();y=(f['class']=='1').to_numpy().astype('int8');step=f.step.to_numpy()
train=step<=34;val=(step>=35)&(step<=41);test=step>=42
assert [sum(train),sum(val),sum(test)]==[29894,7829,8841]
base=list(range(2,167));local=list(range(2,95)); graph=['in_degree','out_degree','degree','component_size','component_density','clustering']
configs=[('old_120_full_165',base,120,31,True),('new_40_full_165',base,40,15,False),('new_40_local_93',local,40,15,False),('new_40_full_plus_graph',base+graph,40,15,False),('new_40_full_plus_sdas',base+['sdas_louvain'],40,15,False),('new_40_full_plus_graph_sdas',base+graph+['sdas_louvain'],40,15,False),('new_40_local_plus_graph',local+graph,40,15,False),('new_40_local_plus_sdas',local+['sdas_louvain'],40,15,False)]
records=[]
for title,cols,iters,leaf,impute in configs:
  X=f[cols].to_numpy(dtype='float32'); model=HistGradientBoostingClassifier(max_iter=iters,max_leaf_nodes=leaf,l2_regularization=1,random_state=42)
  if impute:model=make_pipeline(SimpleImputer(strategy='median'),model)
  model.fit(X[train],y[train]); pv=model.predict_proba(X[val])[:,1];pt=model.predict_proba(X[test])[:,1]
  r={'name':title,'n_features':len(cols),'n_estimators':iters,'max_leaf_nodes':leaf,'median_imputed':impute,'test_ap':float(average_precision_score(y[test],pt)),'test_roc_auc':float(roc_auc_score(y[test],pt)),'val_ap':float(average_precision_score(y[val],pv))}
  records.append(r);print(r,flush=True)
pd.DataFrame(records).to_csv(P/'matched_results.csv',index=False)
(P/'methods.json').write_text(json.dumps({'date':'2026-10-22','setting':'Retrospective end-of-time-step Elliptic, not online prediction','labels':'1 illicit, 2 licit; unknown excluded','split':'1-34 train,35-41 validation,42-49 test','counts':{'train':int(train.sum()),'val':int(val.sum()),'test':int(test.sum())},'metric':'sklearn average_precision_score','features':'93 local + 72 aggregated','graphs':'Cached current-time-step graph features may contain adjacency not available at individual transaction arrival','sdas':'step-local Louvain SDAS adaptation, not exact GATE V1 original','versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'elapsed_s':round(time.time()-start,1)},indent=2))
print('FINISHED',round(time.time()-start,1),flush=True)
