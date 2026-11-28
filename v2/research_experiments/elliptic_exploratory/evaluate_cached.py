from pathlib import Path
import sys
sys.path.insert(0,'/mnt/data/GATE_Elliptic_Benchmark')
import benchmark
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
class FastHGB(HGB):
    def __init__(self,max_iter=120,l2_regularization=1,random_state=42):
        super().__init__(max_iter=40,max_leaf_nodes=15,l2_regularization=l2_regularization,random_state=random_state)
benchmark.HistGradientBoostingClassifier=FastHGB
benchmark.graph_features=lambda f,ed:pd.read_pickle('/mnt/data/GATE_Elliptic_Executed/graph_features.pkl')
benchmark.main()
