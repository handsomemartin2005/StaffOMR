"""Post-hoc control: page-level key sharing with unchanged additive fusion."""
from pathlib import Path
import cv2
import torch
import numpy as np
from acl_ol_hvsm_gate import EXP, Data, models, Context, predict_views, score, prepare_panels
from acl_ol_hvsm_dev import FOLDER, freeze
from acl_cohorts import ROOT, SEEDS, sha, load, save, validate
from staff_query_data import strips
from hvsm_gate import fuse, share_keys

OUT = EXP/'sum_page'


def sum_page(memory,reader,pages):
    votes = fuse(memory,reader,'sum')
    return share_keys(votes,{s:pages[s[0]] for s in votes})


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    rows = freeze()
    cfg = dict(post_hoc=True,runner=sha(Path(__file__)),dev=sha(FOLDER/'manifest.json'),
               initial=sha(EXP/'protocol.json'),followup=sha(EXP/'followup.json'),seeds=SEEDS)
    fp = OUT/'protocol.json'
    if fp.exists():
        assert load(fp)==cfg
    else:
        save(fp,cfg)
    data = Data()
    main,extra = prepare_panels(data)
    pending = []
    for r in rows:
        validate(r)
        i = r['id']
        assert i not in data.rows
        data.rows[i] = r
        data.cache[i] = []
        for j,(im,_) in enumerate(strips(ROOT/r['image'],True,False,True)):
            pending.append((i,j,im,np.empty((0,10))))
    for n in range(0,len(pending),32):
        block = pending[n:n+32]
        vec = data.enc([e[2] for e in block]).clone()
        for e,v in zip(block,vec):
            data.cache[e[0]].append((e,v))
    dev = [r['id'] for r in rows]
    pages = {i:data.rows[i]['page'] for i in main+extra+dev}
    assert len(set(pages.values()))==90
    for seed in SEEDS:
        # Keep original batch shapes for each panel's header inference.
        for targets,panels in [(main+extra,[('main',main),('extra',extra)]),(dev,[('dev30',dev)])]:
            model,vsm,reader,t = models(data,targets,seed)
            ctx = Context(model)
            memory = sum_page(vsm,reader,pages)
            for panel,ids in panels:
                folder = OUT/str(seed)/panel
                pred = predict_views(model,ctx,data,ids,memory)
                rec = dict(protocol=sha(fp),threshold=t)
                for mode,v in pred.items():
                    path = folder/(mode+'.json')
                    save(path,v)
                    total,by_page = score(data.rows,v,data.gold,t)
                    rec[mode] = dict(total=total,pages=by_page,hash=sha(path))
                    print(seed,panel,mode,total['event_f1'],flush=True)
                save(folder/'score.json',rec)

if __name__=='__main__':
    run()
