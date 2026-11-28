#!/usr/bin/env python3
"""GATE M11 minimal subgraph-size-only control baseline.

NOT GATE. Use only AFTER dataset audit, and once per frozen real-data test.
Input = official_split_manifest.csv from audit_elliptic2.py.
Positive = 'suspicious'/'illicit' (case-insensitive); negative = 'licit'/'benign'.
Unknowns omitted, not silently treated as negative. This script does not perform
full graph training, and should not be presented as a competitive GNN benchmark.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

POS={'illicit','suspicious','1','positive'}
NEG={'licit','benign','0','negative'}

def read_manifest(file):
    data=[]
    with file.open(newline='') as f:
        for row in csv.DictReader(f):
            value=row['label'].strip().lower()
            if value not in POS|NEG:continue
            data.append({'cc':row['ccId'],'split':row['split'],
                         'y':int(value in POS), 'x':float(np.log1p(int(row['n_nodes'])))})
    return data

def get_split(data,s):
    subset=[row for row in data if row['split']==s]
    x=np.array([row['x'] for row in subset],dtype=float).reshape(-1,1)
    y=np.array([row['y'] for row in subset],dtype=int)
    if len(subset)==0: raise ValueError(f'No {s} entries with known labels')
    if len(np.unique(y))<2: raise ValueError(f'{s} subset has only one class; cannot evaluate AP/ROC reliably')
    return x,y

def summary(y,score):
    out={'n':int(y.size),'positive_count':int(y.sum()),'positive_rate':float(y.mean()),
         'AP':float(average_precision_score(y,score)),
         'ROC_AUC':float(roc_auc_score(y,score)),
         'brier':float(brier_score_loss(y,score))}
    for pct in (.01,.02,.05):
        k=max(1,int(np.ceil(len(y)*pct)))
        ix=np.argsort(-score,kind='mergesort')[:k]
        out[f'top_{pct:.0%}_labeled_sample_recall']=float(y[ix].sum()/y.sum())
    return out

def main(manifest:Path, output:Path):
    data=read_manifest(manifest)
    xtr,ytr=get_split(data,'train');xva,yva=get_split(data,'val');xte,yte=get_split(data,'test')
    models={
       'size_only_logistic':make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced',max_iter=300,random_state=42)),
       'size_only_random_forest':RandomForestClassifier(n_estimators=150,max_depth=6,min_samples_leaf=10,class_weight='balanced',random_state=42,n_jobs=1)
    }
    results={}
    for name,model in models.items():
        model.fit(xtr,ytr)
        validation=model.predict_proba(xva)[:,1]
        # ALL model definitions frozen; train on train only, no val refit.
        results[name]={'validation':summary(yva,validation),'model':model}
    winner=max(results,key=lambda name:results[name]['validation']['AP'])
    for name in results:
        del results[name]['model']
    selected=models[winner]
    test=selected.predict_proba(xte)[:,1]
    results[winner]['test']=summary(yte,test)
    output.mkdir(parents=True,exist_ok=True)
    result={'status':'real_Elliptic2_only_if_input_is_official_data',
            'primary_metric':'average_precision_score',
            'label_policy':'Known licit/illicit only; unknown excluded',
            'features':['log1p(n_nodes)'],
            'selection':'Choose logistic or random forest by val AP; report test only for selected model',
            'selected_model':winner,
            'results':results,'limitations':[
                'Node-count-only is a trivial non-graph baseline; it does not implement GATE.',
                'Random/official row-order split may exhibit cross-split entities; inspect audit results before using conclusions.',
                'Top-k recall computed among known-labeled subgraphs only, not a real investigator alert yield.',
                'This workflow has no temporal validation and no conventional banking data.'
            ]}
    (output/'size_only_results.json').write_text(json.dumps(result,indent=2))
    with (output/'size_only_selected_test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['ccId','y','score'])
        for row,s in zip((r for r in data if r['split']=='test'),test):w.writerow([row['cc'],row['y'],float(s)])
    print(json.dumps({'selected_model':winner,'validation_AP':results[winner]['validation']['AP'],
                       'test_AP':results[winner]['test']['AP'],'note':'size-only control, not GATE'},indent=2))
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--manifest',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    args=a.parse_args();main(args.manifest,args.output)
