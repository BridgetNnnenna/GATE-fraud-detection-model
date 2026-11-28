#!/usr/bin/env python3
"""M9 - frozen exploratory chronological GATE learner-stack analogue on Elliptic.

Does NOT reconstruct full original GATE account features or demonstrate pre-transaction scoring.
Uses exact original RF/GB/MLP learners and meta-logistic settings with time-ordered OOF
rather than cross_validate's non-temporal KFold (leakage danger). All preprocessing
fit only to each training window. Elliptic features and cached snapshot graph/SDAS.
"""
from pathlib import Path
import zipfile, time, json, warnings, hashlib, os, platform
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np, pandas as pd, sklearn, scipy
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
START = time.time()

def log(*a): print(*a,flush=True)

def md5(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

log('Loading Elliptic...')
with zipfile.ZipFile(HERE.parent/'archive.zip') as z:
    def find(q): return next(x for x in z.namelist() if x.endswith(q))
    with z.open(find('elliptic_txs_classes.csv')) as fh:
        labs=pd.read_csv(fh,dtype={'txId':str,'class':str})
    with z.open(find('elliptic_txs_features.csv')) as fh:
        feat=pd.read_csv(fh,header=None,dtype={0:str,1:'int16'})
assert feat.shape==(203769,167),feat.shape
feat=feat.rename(columns={0:'txId',1:'step'})
assert labs.txId.is_unique and feat.txId.is_unique
cached=pd.read_pickle(HERE/'graph_features.pkl'); cached['txId']=cached.txId.astype(str)
sdas=pd.read_pickle(HERE/'sdas_louvain_features.pkl');sdas['txId']=sdas.txId.astype(str)
assert cached.txId.is_unique and sdas.txId.is_unique
feat=feat.merge(labs,on='txId',validate='one_to_one').merge(cached,on='txId',validate='one_to_one').merge(sdas[['txId','sdas_louvain']],on='txId',validate='one_to_one')
feat=feat[feat['class'].isin(['1','2'])].copy().reset_index(drop=True)  # preserve raw Elliptic row order for M8 exact comparability
step=feat['step'].to_numpy(); y=(feat['class']=='1').to_numpy(dtype=np.int8)
train=(step<=34); val=(step>=35)&(step<=41);test=(step>=42)&(step<=49)
assert [sum(train),sum(val),sum(test)]==[29894,7829,8841]
assert [int(y[train].sum()),int(y[val].sum()),int(y[test].sum())][2]==408
config_cols={'original_165':list(range(2,167)),'plus_graph_sdas_172':list(range(2,167))+['in_degree','out_degree','degree','component_size','component_density','clustering','sdas_louvain']}
# Explicit expanding-window OOF. Val portions of train 1-34 only.
oof_windows=[(19,20,24),(24,25,29),(29,30,34)]
META = LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42,solver='lbfgs')

def learners():
    return [
      ('RF', RandomForestClassifier(n_estimators=150,max_depth=10,class_weight='balanced',random_state=42,n_jobs=2)),
      ('GB', GradientBoostingClassifier(n_estimators=100,max_depth=3,learning_rate=0.1,random_state=42)),
      ('MLP', MLPClassifier(hidden_layer_sizes=(32,16),max_iter=200,random_state=42,early_stopping=True)),
    ]

def metrics(yy,pp):
    return {'ap':float(average_precision_score(yy,pp)),'roc_auc':float(roc_auc_score(yy,pp)), 'n':int(len(yy)), 'positives':int(yy.sum())}

rows=[]; preds={'txId':feat.txId[test].to_numpy(),'time_step':step[test], 'y':y[test]};
meta_record={}; fit_times={}
for cname,cols in config_cols.items():
    X=feat[cols].to_numpy(dtype='float32')
    Xtr,Xva,Xte=X[train],X[val],X[test]
    log('RUN',cname, 'dims',X.shape,'t+',round(time.time()-START,1))
    # One HGB for a same-feature comparator, as in milestone8.
    t0=time.time();hgb=HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,l2_regularization=1,random_state=42)
    hgb.fit(Xtr,y[train]);hva=hgb.predict_proba(Xva)[:,1];hte=hgb.predict_proba(Xte)[:,1]
    fit_times[cname+'_HGB40']=time.time()-t0
    preds[cname+'_HGB40']=hte
    rows.append(dict(model='HGB40',feature_set=cname,split='validation',**metrics(y[val],hva)))
    rows.append(dict(model='HGB40',feature_set=cname,split='test',**metrics(y[test],hte)))
    log('HGB',cname,'AP',rows[-1]['ap'],'t+',round(time.time()-START,1))
    # OOF preds to train logistic meta; preprocessing all within each temporal fold.
    oof=np.full((len(y),3),np.nan,dtype=np.float64)
    oof_mask=np.zeros(len(y),dtype=bool)
    for k,(train_until,valid_start,valid_end) in enumerate(oof_windows):
        tr=step<=train_until; va=(step>=valid_start)&(step<=valid_end)
        assert va.sum()>0 and tr.sum()>0 and np.max(step[tr])<np.min(step[va])
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        scal=StandardScaler()
        xt=scal.fit_transform(imp.fit_transform(X[tr]));xv=scal.transform(imp.transform(X[va]))
        log('fold',k+1,'train',int(tr.sum()),'valid',int(va.sum()),'positives',int(y[tr].sum()),int(y[va].sum()))
        for j,(name,proto) in enumerate(learners()):
            start=time.time()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',category=sklearn.exceptions.ConvergenceWarning)
                m=clone(proto).fit(xt,y[tr])
            oof[va,j]=m.predict_proba(xv)[:,1]
            log('  ',name, 'fold',k+1,'sec',round(time.time()-start,1),'t+',round(time.time()-START,1))
        oof_mask|=va
    assert np.isfinite(oof[oof_mask]).all()
    assert not (oof_mask & (step>34)).any()
    meta=clone(META).fit(oof[oof_mask],y[oof_mask])
    meta_record[cname]={'windows':oof_windows,'oof_count':int(oof_mask.sum()),'oof_positives':int(y[oof_mask].sum()),'coefficients':meta.coef_.tolist(),'intercept':meta.intercept_.tolist()}
    # Refit each base learner on entire train; held-out validation and test
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    scaler=StandardScaler(); xtr=scaler.fit_transform(imp.fit_transform(Xtr));xva=scaler.transform(imp.transform(Xva));xte=scaler.transform(imp.transform(Xte))
    val_stack=np.zeros((len(xva),3));test_stack=np.zeros((len(xte),3))
    for j,(name,proto) in enumerate(learners()):
        t0=time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',category=sklearn.exceptions.ConvergenceWarning)
            m=clone(proto).fit(xtr,y[train])
        val_stack[:,j]=m.predict_proba(xva)[:,1]
        test_stack[:,j]=m.predict_proba(xte)[:,1]
        fit_times[cname+'_'+name]=time.time()-t0
        preds[cname+'_'+name]=test_stack[:,j]
        rows.extend([dict(model=name,feature_set=cname,split=which,**metrics(yobs,p)) for which,yobs,p in [('validation',y[val],val_stack[:,j]),('test',y[test],test_stack[:,j])]])
        log('  full',name, 'test AP',round(rows[-1]['ap'],6),'sec',round(time.time()-t0,1))
    for which,ystar,mat in [('validation',y[val],val_stack),('test',y[test],test_stack)]:
        prob=meta.predict_proba(mat)[:,1]
        rows.append(dict(model='GATE_temporal_stack',feature_set=cname,split=which,**metrics(ystar,prob)))
        if which=='test':preds[cname+'_GATE_temporal_stack']=prob
        log('  stacked',cname,which,'AP',round(rows[-1]['ap'],6),'ROC',round(rows[-1]['roc_auc'],6))
    pd.DataFrame(rows).to_csv(HERE/'metrics.csv',index=False)
    pd.DataFrame(preds).to_csv(HERE/'test_predictions.csv',index=False)

# Post hoc diagnostic: controlled analyst capacity among only known-labeled test transactions.
pr=pd.DataFrame(preds)
ks=[int(round(len(pr)*q)) for q in (0.01,0.02,0.05)]
ytest=pr.y.to_numpy()
budget=[]
for col in [c for c in pr if c not in ('txId','time_step','y')]:
    p=pr[col].to_numpy()
    for q,k in zip((0.01,0.02,0.05),ks):
        idx=np.argsort(-p,kind='stable')[:k]
        hits=int(ytest[idx].sum());budget.append({'model':col,'budget_pct':100*q,'alerts':k,'illicit_labeled_found':hits,'precision':hits/k,'recall':hits/int(ytest.sum())})
pd.DataFrame(budget).to_csv(HERE/'topk_labeled_only.csv',index=False)
# Exploratory cluster bootstrap of full feature+graph stack minus all-165 stack.
valid=['original_165_GATE_temporal_stack','plus_graph_sdas_172_GATE_temporal_stack']
if all(c in pr for c in valid):
    rng=np.random.default_rng(421); uniq=np.unique(pr.time_step); samples=[]
    indices={i:np.flatnonzero(pr.time_step.to_numpy()==i) for i in uniq}
    for _ in range(1000):
        chosen=rng.choice(uniq,size=len(uniq),replace=True)
        ix=np.concatenate([indices[t] for t in chosen]); yboot=ytest[ix]
        if yboot.sum()==0 or yboot.sum()==len(yboot):continue
        samples.append(float(average_precision_score(yboot,pr[valid[1]].to_numpy()[ix])-average_precision_score(yboot,pr[valid[0]].to_numpy()[ix])))
    bootstrap={'comparison':valid[1]+' minus '+valid[0],'resampling_unit':'time_step','n_steps':len(uniq),'n_replicates':len(samples),'percentile_95':np.quantile(samples,[.025,.975]).tolist() if samples else None,'observed_diff':float(average_precision_score(ytest,pr[valid[1]])-average_precision_score(ytest,pr[valid[0]]))}
    (HERE/'exploratory_block_bootstrap.json').write_text(json.dumps(bootstrap,indent=2))
meta_dict={'archive_sha256':md5(HERE.parent/'archive.zip'),'research_repo_sha256':md5(HERE.parent/'GATE-fraud-detection-model-main.zip'),'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'train_steps':[1,34],'validation_steps':[35,41],'test_steps':[42,49],'train_n':int(train.sum()),'val_n':int(val.sum()),'test_n':int(test.sum()),'test_n_pos':int(y[test].sum()),'positive_label':'1 illicit-attributed, 2 licit-attributed; unknown excluded','feature_sets':{key:list(map(str,cols)) for key,cols in config_cols.items()},'evaluation':'end-of-time-step retrospective, NOT arrival-time realtime; cached graph features may use same-snapshot future edges','meta':meta_record,'fit_times_sec':fit_times,'total_run_seconds':round(time.time()-START,2),'important_limitations':['Original 165 features include Elliptic neighborhood aggregates','Dataset lacks named customer/account and faithful original GATE engineered features','Only 8 test time steps and test period studied before','Not independent institutional banking AML validation','Temporal OOF stacking differs from GATE V1 original cv=3 to prevent future-fold training','Fixed model settings not hyperparameter optimized, avoid superiority claims']}
(HERE/'run_metadata.json').write_text(json.dumps(meta_dict,indent=2))
log('COMPLETED', round(time.time()-START,1), 'seconds')
log(pd.DataFrame(rows).query("split=='test'")[['model','feature_set','ap','roc_auc']].to_string(index=False))
