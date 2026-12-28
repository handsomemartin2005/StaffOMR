import sys,runpy,torch
from pathlib import Path
d=Path(__file__).resolve().parent
e=d.parent/'external_comparison_v1'
sys.path.insert(0,str(e))
import freeze as f
f.D=d
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(0.30)
rows=[dict(r,models=['SMT'],smoke=False) for r in f.load(e/'manifest.json') if r['dataset']=='OLiMPiC']
assert len(rows)==34 and len(set(r['page'] for r in rows))==10
for r in rows:
 for k in ('image','reference'): assert f.sha(f.ROOT/r[k])==r[k+'_sha256']
f.save(d/'manifest.json',rows)
sys.argv=[str(e/'infer.py'),'SMT']
runpy.run_path(sys.argv[0],run_name='__main__')
