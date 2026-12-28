import sys,runpy,torch
from pathlib import Path
d=Path(__file__).resolve().parent
e=d.parent/'external_comparison_v1'
sys.path.insert(0,str(e))
import freeze as f
f.D=d
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.30)
load=f.load
f.load=lambda p:load(d/'full.json' if p==d/'manifest.json' else p)
sys.argv=[str(e/'infer.py'),'SMT']
runpy.run_path(sys.argv[0],run_name='__main__')
