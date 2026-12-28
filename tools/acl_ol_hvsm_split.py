"""Exploratory follow-up: shared keys with the split clef/key weighting."""
from pathlib import Path
import cv2
import torch
from acl_cohorts import SEEDS,load,save,sha
from acl_ol_hvsm_gate import EXP, Data, prepare_panels, protocol, models, predict_views, Context, score
from hvsm_gate import fuse, share_keys

FOLLOW = ('split_system', 'split_page')


def split_vote(memory, reader, pages, arm='split_system'):
    if arm not in FOLLOW:
        raise ValueError(arm)
    local = fuse(memory,reader,'split')
    group = {s:s[0] if arm == 'split_system' else pages[s[0]] for s in local}
    return share_keys(local,group)


def config():
    assert protocol() == load(EXP/'protocol.json')
    return dict(arms=list(FOLLOW), exploratory=True, parent=sha(EXP/'protocol.json'),
                runner=sha(Path(__file__)), rationale='After first-seed results for initial seven arms')


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    fp = EXP/'followup.json'
    if fp.exists():
        assert load(fp) == config()
    else:
        save(fp, config())
    data = Data()
    main,extra = prepare_panels(data)
    targets = main+extra
    pages = {i:data.rows[i]['page'] for i in targets}
    assert len({pages[i] for i in targets})==60
    for seed in SEEDS:
        model,vsm,reader,threshold = models(data,targets,seed)
        ctx = Context(model)
        for arm in FOLLOW:
            memory = split_vote(vsm,reader,pages,arm)
            for panel,ids in [('main',main),('extra',extra)]:
                dest = EXP/str(seed)/arm/panel
                if (dest/'score.json').exists():
                    assert load(dest/'score.json')['protocol']==sha(fp)
                    continue
                preds = predict_views(model,ctx,data,ids,memory)
                rec = dict(protocol=sha(fp),threshold=threshold)
                for mode,pred in preds.items():
                    total,by_page = score(data.rows,pred,data.gold,threshold)
                    assert total['reference']==(1798 if panel=='main' else 12976)
                    file = dest/(mode+'.json')
                    save(file,pred)
                    rec[mode] = dict(total=total,pages=by_page,hash=sha(file))
                save(dest/'score.json',rec)
                print(seed,arm,panel,*[round(rec[m]['total']['event_f1'],3) for m in preds],flush=True)

if __name__=='__main__':
    run()
