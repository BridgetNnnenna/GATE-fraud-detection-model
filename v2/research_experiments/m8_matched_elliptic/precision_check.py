from pathlib import Path
import zipfile,time
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score,roc_auc_score
P=Path(__file__).resolve().parent
with zipfile.ZipFile(P.parent/'archive.zip') as z:
 with z.open(next(n for n in z.namelist() if 'features' in n)) as h:f=pd.read_csv(h,header=None)
 with z.open(next(n for n in z.namelist() if 'classes' in n)) as h:c=pd.read_csv(h)
f.columns=['txId','time_step']+[f'f{i}' for i in range(165)];f.txId=f.txId.astype(str);c.txId=c.txId.astype(str);c['label']=c['class'].astype(str).map({'1':1,'2':0});df=f.merge(c[['txId','label']],on='txId',how='left',validate='one_to_one'); tr=(df.time_step<=34)&df.label.notna();te=(df.time_step>=42)&df.label.notna();cols=[f'f{i}' for i in range(165)]
y=df.loc[te,'label'].to_numpy().astype(int)
for dtype in ['float64','float32']:
  model=make_pipeline(SimpleImputer(strategy='median'),HistGradientBoostingClassifier(max_iter=120,l2_regularization=1,random_state=42))
  X=df[cols].to_numpy(dtype=dtype)
  model.fit(X[tr],df.loc[tr,'label'].astype(int));p=model.predict_proba(X[te])[:,1]
  print(dtype,'AP',average_precision_score(y,p),'ROC',roc_auc_score(y,p),flush=True)
