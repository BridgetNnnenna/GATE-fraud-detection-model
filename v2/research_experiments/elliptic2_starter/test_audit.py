"""Smoke-test with explicitly ARTIFICIAL mini CSVs; no claims about Elliptic2 results."""
from pathlib import Path
import tempfile,csv,sys
from audit_elliptic2 import audit

def write(path, fieldnames, rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(fieldnames); w.writerows(rows)

def test():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t); ds=root/'fixture';ds.mkdir()
        cc=[[str(i), 'licit' if i%2 else 'suspicious'] for i in range(1,21)]
        write(ds/'connected_components.csv',['ccId','ccLabel'],cc)
        member=[]
        for i in range(1,21):member += [[f'node_{i}',str(i)],[f'other_{i}',str(i)]]
        # first seen 8 => val; 9 => test, 10 => train, etc. `node_1` shared with cc9 (test).
        member.append(['node_1','9'])
        write(ds/'nodes.csv',['clId','ccId'],member)
        write(ds/'edges.csv',['clId1','clId2'],[])
        write(ds/'background_nodes.csv',['clId'],[])
        write(ds/'background_edges.csv',['clId1','clId2'],[])
        out=root/'out';result=audit(ds,out)
        assert result['connected_components']==20
        assert result['official_first_seen_split_counts']=={'train':16,'val':2,'test':2}
        assert result['clusters_shared_across_official_splits']==1
        assert result['clusters_reused_in_multiple_labeled_subgraphs']==1
        print('PASS: artificial-fixture test; official split and overlap detection correct')

if __name__=='__main__':test()
