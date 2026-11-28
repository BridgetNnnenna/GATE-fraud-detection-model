#!/usr/bin/env python3
"""Post-hoc diagnostics for M9, only original fixed held-out labeled Elliptic test set."""
from pathlib import Path
import zipfile,json
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
HERE=Path(__file__).resolve().parent
pr=pd.read_csv(HERE/'test_predictions.csv',dtype={'txId':str})
keys=['original_165_HGB40','original_165_RF','original_165_GB','original_165_MLP','original_165_GATE_temporal_stack',
      'plus_graph_sdas_172_HGB40','plus_graph_sdas_172_RF','plus_graph_sdas_172_GB','plus_graph_sdas_172_MLP','plus_graph_sdas_172_GATE_temporal_stack']
keys=[k for k in keys if k in pr.columns]
# summary, step stability
res=[];y=pr.y.to_numpy()
for t, group in pr.groupby('time_step',sort=True):
    yy=group.y.to_numpy(); r={'step':int(t),'labeled_n':len(group),'n_illicit':int(yy.sum()),'prevalence':float(yy.mean())}
    for k in keys:
        r[k+'_AP']=float(average_precision_score(yy,group[k].to_numpy())) if 0<yy.sum()<len(yy) else None
    res.append(r)
pd.DataFrame(res).to_csv(HERE/'by_step_test.csv',index=False)
# Report prevalence for all splits based on 2-col feature extract
with zipfile.ZipFile(HERE.parent/'archive.zip') as z:
    with z.open('elliptic_bitcoin_dataset/elliptic_txs_features.csv') as h:
        st=pd.read_csv(h,header=None,usecols=[0,1],dtype={0:str,1:'int16'}).rename(columns={0:'txId',1:'time_step'})
    with z.open('elliptic_bitcoin_dataset/elliptic_txs_classes.csv') as h:
        cl=pd.read_csv(h,dtype={'txId':str,'class':str})
m=st.merge(cl,on='txId',validate='one_to_one')
m['split']=np.select([m.time_step.le(34),m.time_step.le(41)],['train','validation'],default='test')
tally=m.groupby(['split','class']).size().unstack(fill_value=0)
tally['known_n']=tally.get('1',0)+tally.get('2',0)
tally['pos_pct_labeled']=100*tally.get('1',0)/tally['known_n']
tally['known_pct_all']=100*tally['known_n']/tally.sum(axis=1,numeric_only=True) # diagnostic only (includes known_n twice) fix below
# Correct denominator by direct counts over raw
counts=m.groupby('split').size();tally['all_transactions']=counts
tally['known_pct_all']=100*tally['known_n']/counts
tally.to_csv(HERE/'split_label_prevalence.csv')
# 1500 paired block re-samples; exploratory with 8 blocks
comparisons=[('Stack-165 vs HGB-165','original_165_GATE_temporal_stack','original_165_HGB40'),
 ('Stack-165 vs RF-165','original_165_GATE_temporal_stack','original_165_RF'),
 ('Stack+Graph+SDAS vs Stack-165','plus_graph_sdas_172_GATE_temporal_stack','original_165_GATE_temporal_stack')]
uniq=np.unique(pr.time_step.to_numpy()); inds={s:np.flatnonzero(pr.time_step.to_numpy()==s) for s in uniq}
rng=np.random.default_rng(20261103)
boot=[]
for name,a,b in comparisons:
    if a not in pr or b not in pr:continue
    pa=pr[a].to_numpy();pb=pr[b].to_numpy()
    obs=float(average_precision_score(y,pa)-average_precision_score(y,pb))
    sam=[]
    for _ in range(1200):
        ts=rng.choice(uniq,len(uniq),replace=True)
        idx=np.concatenate([inds[s] for s in ts]);yy=y[idx]
        if yy.sum()==0 or yy.sum()==len(yy):continue
        sam.append(float(average_precision_score(yy,pa[idx])-average_precision_score(yy,pb[idx])))
    boot.append({'comparison':name,'observed_difference_AP':obs,'n_bootstraps':len(sam),'n_time_step_blocks':len(uniq),'interval_95':list(map(float,np.quantile(sam,[.025,.975]))),'warning':'exploratory, only 8 time steps, previously studied test set'})
(HERE/'posthoc_uncertainty.json').write_text(json.dumps(boot,indent=2))
print('SPLITS\n',tally[['1','2','unknown','all_transactions','pos_pct_labeled','known_pct_all']].to_string() if 'unknown' in tally.columns else tally.to_string())
print('BOOTSTRAP\n',json.dumps(boot,indent=2))
print('BY_STEP\n',pd.DataFrame(res).to_string(index=False))
