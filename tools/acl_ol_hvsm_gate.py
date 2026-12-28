"""Matched OLiMPiC HVSM ablation using frozen EventNet and BiGRU weights."""
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from acl_cohorts import ROOT, D, OL, SEEDS, load, save, sha
from acl_ol_adapt_v2 import OUT, prepare_panels
from acl_ol_header_fusion import KeyNet, read, retrieve, DEST
from acl_ol_memory import Context
from acl_transfer import Data, build, predict_strip, score
from acl_ol_shift_consensus import SHIFT, combine, RESULT
from hvsm_gate import fuse, ARMS

EXP = OUT / 'hvsm_gate'


def protocol():
    prior = load(RESULT/'protocol.json')
    header = load(DEST/'protocol.json')
    assert prior['source'] == sha(DEST/'protocol.json')
    assert prior['script'] == sha(ROOT/'tools/acl_ol_shift_consensus.py')
    assert prior['offsets'] == list(SHIFT) and SEEDS == prior['seeds']
    for p, h in prior['current'].items():
        assert sha(ROOT/p) == h, p
    for k, name in [('script','acl_ol_header_fusion'), ('model','staff_full_header'), ('memory','acl_ol_memory')]:
        assert header[k] == sha(ROOT/f'tools/{name}.py')
    assert sha(D/'manifest.json') == header['main']
    assert sha(D/'replication/manifest.json') == header['extra']
    return dict(arms=list(ARMS), primary='gate', controls=['mean','sum'], seeds=SEEDS,
                views=list(SHIFT), support_pages=50, training_updates=0,
                main=header['main'], extra=header['extra'], prior=sha(RESULT/'protocol.json'),
                gate=sha(ROOT/'tools/hvsm_gate.py'), runner=sha(Path(__file__)),
                prepare=sha(ROOT/'tools/acl_ol_adapt_v2.py'))


def models(data, targets, seed):
    folder = DEST/str(seed)
    meta = load(folder/'training.json')
    support = sum(data.man['supports'][OL][str(seed)][:50], [])
    works = {data.rows[i]['work'] for i in support}
    assert len(works) == 50 and not works.intersection(data.rows[i]['work'] for i in targets)
    ckpath = OUT/'720_50_480/grammar'/OL/str(seed)/'grammar/shot50/selected.pt'
    assert support == meta['support'] == load(ckpath.parent/'result.json')['train']
    assert sha(ckpath) == meta['checkpoint'] and sha(folder/'bigru.pt') == meta['bigru']['hash']
    ck = torch.load(ckpath, map_location='cpu', weights_only=True)
    assert ck['threshold'] == meta['threshold']
    votes = retrieve(data, support, targets)
    net = KeyNet().cuda()
    net.load_state_dict(torch.load(folder/'bigru.pt', map_location='cpu', weights_only=True))
    reader = read(net.eval(), data, targets)
    model = build('grammar', seed)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, votes, reader, ck['threshold']


def predict_views(model, ctx, data, ids, memory):
    single, shifted = {}, {}
    for i in ids:
        single[i], shifted[i] = [], []
        for (_, j, im, _), mem in data.cache[i]:
            ctx.c, ctx.k = memory[i, j]
            views = []
            for s in SHIFT:
                image = np.pad(im, ((0,0),(s,0))) if s else im
                views.append([[conf, p, str(t), int(j), x-s, y, attr]
                              for conf,p,t,x,y,attr in predict_strip(model, image, mem[None]) if x >= s])
            single[i].extend(views[0])
            shifted[i].extend(combine(views))
    return {'single': single, 'shift': shifted}


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    cfg = protocol()
    fp = EXP/'protocol.json'
    if fp.exists():
        assert cfg == load(fp), 'Use a new directory for a changed experiment'
    else:
        save(fp, cfg)
    data = Data()
    main, extra = prepare_panels(data)
    targets = main + extra
    pages = {i: data.rows[i]['page'] for i in targets}
    assert set(map(pages.get,main)).isdisjoint(map(pages.get,extra))
    for seed in SEEDS:
        model, vsm, reader, threshold = models(data, targets, seed)
        ctx = Context(model)
        for arm in ARMS:
            memory = fuse(vsm, reader, arm, pages)
            for panel, ids in [('main', main), ('extra', extra)]:
                dest = EXP/str(seed)/arm/panel
                if (dest/'score.json').exists():
                    assert load(dest/'score.json')['protocol'] == sha(fp)
                    continue
                start = time.monotonic()
                preds = predict_views(model, ctx, data, ids, memory)
                rec = dict(protocol=sha(fp), threshold=threshold, seconds=time.monotonic()-start)
                for mode, pred in preds.items():
                    total, by_page = score(data.rows, pred, data.gold, threshold)
                    assert total['reference'] == (1798 if panel=='main' else 12976)
                    file = dest/(mode+'.json')
                    save(file, pred)
                    rec[mode] = dict(total=total, pages=by_page, hash=sha(file))
                save(dest/'score.json', rec)
                print(seed, arm, panel, *[round(rec[m]['total']['event_f1'], 3) for m in preds],
                      round(rec['seconds'],1), flush=True)

if __name__ == '__main__':
    run()
