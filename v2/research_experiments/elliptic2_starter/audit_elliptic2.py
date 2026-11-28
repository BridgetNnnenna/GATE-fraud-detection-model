#!/usr/bin/env python3
"""GATE M11 Elliptic2 data-integrity and split-overlap audit.

Reads REAL files only when provided; does not train a model. No third-party packages.
The official preprocess_glass.py builds its split in first-appearance order of
ccId in nodes.csv, not row order of connected_components.csv. Reproduce *that*
order, while separately reporting label balance and member overlap.
"""
import argparse, csv, hashlib, json, os, sqlite3, tempfile, time
from collections import Counter, OrderedDict
from pathlib import Path

EXPECTED = ['connected_components.csv','nodes.csv','edges.csv','background_nodes.csv','background_edges.csv']

def colname(names, preferred, desc):
    canon = {name.lower(): name for name in names}
    for p in preferred:
        if p.lower() in canon: return canon[p.lower()]
    raise ValueError(f'Could not identify {desc}; columns={names}. Review schema manually; do not guess.')

def headers(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        row=next(csv.reader(f),None)
    return row or []

def count_and_fingerprint(path):
    h=hashlib.sha256(); n=0
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block);n+=len(block)
    return {'size_bytes':n,'sha256':h.hexdigest()}

def split_by_official_first_seen(first_seen):
    # Exact control flow from official MITIBMxGraph/Elliptic2/preprocess_glass.py.
    return {cc: ('train' if (i%10)<=7 else 'val' if (i%10)==8 else 'test')
            for i,cc in enumerate(first_seen,1)}

def audit(dataset:Path, output:Path):
    missing=[name for name in EXPECTED if not (dataset/name).is_file()]
    if missing: raise FileNotFoundError(f'Missing dataset files: {missing}; no real Elliptic2 scores can be computed.')
    output.mkdir(parents=True,exist_ok=True)
    hdr={name:headers(dataset/name) for name in EXPECTED}
    cccol=colname(hdr['connected_components.csv'],['ccId','ccid'], 'component ID')
    labcol=colname(hdr['connected_components.csv'],['ccLabel','cclabel'], 'component label')
    nodecc=colname(hdr['nodes.csv'],['ccId','ccid'],'nodes membership component ID')
    nodeid=colname(hdr['nodes.csv'],['clId','clid'],'nodes membership cluster ID')

    labels={}; counts=Counter(); total_cc=0
    with (dataset/'connected_components.csv').open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            cc=row[cccol]; lab=row[labcol].strip()
            if cc in labels: raise ValueError(f'Duplicate component ID {cc}')
            labels[cc]=lab;counts[lab]+=1;total_cc+=1

    # First pass: first-occurrence order, and node count per component.
    first_seen=OrderedDict(); member_counts=Counter(); unknown_components=Counter(); n_members=0
    with (dataset/'nodes.csv').open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            cc=row[nodecc];cl=row[nodeid]
            if cc not in labels: unknown_components[cc]+=1; continue
            if cc not in first_seen: first_seen[cc]=None
            member_counts[cc]+=1; n_members+=1
    if unknown_components:
        raise ValueError(f'nodes.csv contains {sum(unknown_components.values())} rows with unknown ccIds; examples {unknown_components.most_common(3)}')
    official=split_by_official_first_seen(first_seen)
    never_seen=set(labels)-set(first_seen)
    if never_seen:
        # Official script omits such components; report rather than silently invent split.
        print(f'WARNING: {len(never_seen)} connected components never appear in nodes.csv')
    split_lab=Counter((official[cc],labels[cc]) for cc in first_seen)
    split_size=Counter(official.values())

    # SQLite avoids loading all cluster IDs into RAM. The index file is temporary.
    dbtmp=tempfile.NamedTemporaryFile(prefix='gate_elliptic2_overlap_',suffix='.db',dir=output,delete=False)
    dbname=dbtmp.name;dbtmp.close()
    con=sqlite3.connect(dbname)
    try:
        con.execute('PRAGMA synchronous=OFF');con.execute('PRAGMA journal_mode=OFF')
        con.execute('CREATE TABLE memberships(cluster TEXT NOT NULL, cc TEXT NOT NULL, split TEXT NOT NULL)')
        batch=[];seenrows=0
        with (dataset/'nodes.csv').open(newline='',encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                cc=row[nodecc]
                if cc not in official:continue
                batch.append((row[nodeid],cc,official[cc]));seenrows+=1
                if len(batch)>=100000:
                    con.executemany('INSERT INTO memberships VALUES (?,?,?)',batch);batch.clear()
        if batch: con.executemany('INSERT INTO memberships VALUES (?,?,?)',batch)
        con.commit()
        # Two indices allow nodes shared by train/test to be identified exactly.
        con.execute('CREATE INDEX cl_index ON memberships(cluster)')
        overlap_sample=con.execute('''SELECT cluster, GROUP_CONCAT(DISTINCT split) AS splits,
           COUNT(DISTINCT cc) AS subgraph_count
           FROM memberships GROUP BY cluster HAVING COUNT(DISTINCT split)>1 LIMIT 20''').fetchall()
        shared_clusters=con.execute('''SELECT COUNT(*) FROM (
            SELECT cluster FROM memberships GROUP BY cluster HAVING COUNT(DISTINCT split)>1
           )''').fetchone()[0]
        repeat_clusters=con.execute('''SELECT COUNT(*) FROM (
            SELECT cluster FROM memberships GROUP BY cluster HAVING COUNT(DISTINCT cc)>1
           )''').fetchone()[0]
        duplicate_memberships=con.execute('''SELECT COUNT(*) FROM (
          SELECT cluster,cc,COUNT(*) n FROM memberships GROUP BY cluster,cc HAVING n>1)''').fetchone()[0]
    finally:
        con.close();os.unlink(dbname)

    report={
      'status':'real_dataset_audit_completed','dataset_kind':'Elliptic2 official real Bitcoin network, subgraph labels',
      'dataset':str(dataset),'schema':hdr,
      'connected_components':total_cc,'connected_component_labels':dict(counts),
      'components_present_in_nodes':len(first_seen),'components_missing_node_membership':len(never_seen),
      'nodes_membership_rows':n_members,'official_first_seen_split_counts':dict(split_size),
      'official_first_seen_split_label_counts':[
        {'split':s,'label':lab,'n':n} for (s,lab),n in sorted(split_lab.items())],
      'clusters_reused_in_multiple_labeled_subgraphs':repeat_clusters,
      'clusters_shared_across_official_splits':shared_clusters,
      'duplicate_cluster_subgraph_memberships':duplicate_memberships,
      'shared_cluster_examples':[
       {'cluster':cl,'splits':splits,'subgraphs':n} for cl,splits,n in overlap_sample],
      'input_metadata_hashes':{n:count_and_fingerprint(dataset/n) for n in ('connected_components.csv','nodes.csv')},
      'notes':[
       'This is a data integrity / split-overlap audit, not predictive model validation.',
       'Official split is determined by first appearance of subgraphs in nodes.csv and modulo-10 ordering.',
       'Overlapping subgraph members should be investigated for dependence and potential train/test leakage, but their existence alone is not proof of label leakage.',
       'Feature extraction from the background graph may still be transductive even if member overlap is zero.',
       'No assertion about real-time detection, U.S. bank monitoring, or SAR decisions can be drawn.',
      ]
    }
    (output/'audit_results.json').write_text(json.dumps(report,indent=2))
    with (output/'official_split_manifest.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['ccId','label','split','n_nodes','first_seen_rank'])
        for i,cc in enumerate(first_seen,1):w.writerow([cc,labels[cc],official[cc],member_counts[cc],i])
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True,help='Folder with original five Elliptic2 CSVs')
    p.add_argument('--output',type=Path,required=True,help='Where to save audit_results.json and official_split_manifest.csv')
    a=p.parse_args()
    r=audit(a.dataset,a.output)
    print(json.dumps({k:r[k] for k in ['status','connected_components','components_present_in_nodes','clusters_reused_in_multiple_labeled_subgraphs','clusters_shared_across_official_splits','official_first_seen_split_counts']},indent=2))
