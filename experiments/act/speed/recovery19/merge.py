"""Merge the 229 original and 36 new trajectories, validating first-frame positions."""
import json
import sys
from pathlib import Path

import pyarrow.dataset as arrow
from lerobot.datasets.aggregate import aggregate_datasets

study = Path(__file__).resolve().parent
sys.path.insert(0, str(study.parents[1]))
from train import positions, read

datasets = study / "datasets/local-validation"
base=study.parent.parent/'repair/datasets/local-validation/v6-edges'
batches=[read(study/x/'accepted.json') for x in ('southwest','southeast','dusk')]
paths=[base]+[datasets/b['name'] for b in batches]
starts=[]
for p,n in zip(paths,[229]+[b['accepted'] for b in batches],strict=True):
    info=read(p/'meta/info.json')
    assert info['total_episodes']==n and info['total_frames']==2275*n and info['fps']==60
    rows=positions(p)
    assert len(rows)==n
    starts.extend(rows)
    print(p.name,n,min(r[1] for r in rows),max(r[1] for r in rows),flush=True)
assert len(set(starts))==len(starts)
merged=datasets/'fix19-all'
assert not merged.exists()
aggregate_datasets(repo_ids=['local-validation/'+p.name for p in paths],roots=paths,aggr_repo_id='local-validation/'+merged.name,aggr_root=merged)
assert positions(merged)==starts
info=read(merged/'meta/info.json')
assert info['total_frames']==2275*len(starts) and info['total_episodes']==len(starts)
episodes=arrow.dataset(merged/'meta/episodes',format='parquet').to_table()
assert sorted(episodes['episode_index'].to_pylist())==list(range(len(starts))) and set(episodes['length'].to_pylist())=={2275}
with open(study/'verified.json','x') as f:json.dump(dict(episodes=len(starts),frames=info['total_frames'],batches=batches,positions=starts),f)
print('Verified',len(starts),info['total_frames'])
