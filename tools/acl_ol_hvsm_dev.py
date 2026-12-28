"""Separate development check on 30 other OLiMPiC works. One full page per work."""
import random
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from acl_cohorts import D, ROOT, OL, SEEDS, load, save, sha, pixels, validate
from acl_ol_hvsm_gate import EXP, Data, models, Context, predict_views, score
from acl_ol_hvsm_split import split_vote, config
from hvsm_gate import fuse
from acl_ol_hvsm_audit import paired_stats, differences, verify_fixed_events
from staff_query_data import strips
from check_works import signatures
import acl_rescore as sc

FOLDER = EXP/'dev30'
CORPUS = ROOT/'.local-tools/olimpic-1.0-synthetic'
CASES = ('mean','sum','split','split_page')


def freeze():
    assert config()==load(EXP/'followup.json')
    source = CORPUS/'samples.dev.txt'
    man = load(D/'manifest.json')
    prior = list(man['rows'].values())+load(D/'replication/manifest.json')['rows']
    used = {r['work'] for r in prior if r['dataset']==OL}
    seen = {r['pixels'] for r in prior}
    titles,grams = set(),set()
    for i in man['folds'][OL]['train']['480'] + man['folds'][OL]['val']:
        a,b = signatures(man['rows'][i])
        titles.update(a)
        grams.update(b)
    for r in prior:
        if r['dataset']==OL:
            a,b = signatures(r)
            titles.update(a)
            grams.update(b)
    pages = defaultdict(list)
    for s in source.read_text().split():
        pages[s.rsplit('-s',1)[0]].append(s)
    order = sorted(pages)
    random.Random(812413).shuffle(order)
    rows = []
    for page in order:
        work = page.split('/')[1]
        if work in used:
            continue
        candidates = []
        for s in sorted(pages[page]):
            im,ref = CORPUS/(s+'.png'), CORPUS/(s+'.musicxml')
            row = dict(id=s.replace('/','_'),dataset=OL,work=work,page=page,test=True,
                       image=im.relative_to(ROOT).as_posix(),reference=ref.relative_to(ROOT).as_posix(),
                       image_sha256=sha(im),reference_sha256=sha(ref),pixels=pixels(im))
            a,b = signatures(row)
            if a&titles or b&grams or row['pixels'] in seen:
                break
            candidates.append(row)
        else:
            rows.extend(candidates)
            used.add(work)
            seen.update(r['pixels'] for r in candidates)
            if len({r['work'] for r in rows})==30:
                break
    assert len({r['work'] for r in rows})==30
    cfg = dict(seed=812413,arms=list(CASES),candidate='split_page',split=sha(source),rows=rows,
               followup=sha(EXP/'followup.json'),runner=sha(Path(__file__)))
    fp = FOLDER/'manifest.json'
    if fp.exists():
        assert load(fp)==cfg
    else:
        save(fp,cfg)
    print('Frozen development sample',len(rows),flush=True)
    return rows


def run():
    rows = freeze()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    data = Data()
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
    targets = [r['id'] for r in rows]
    pages = {r['id']:r['page'] for r in rows}
    keys = sorted(set(pages.values()))
    totals,records,pairs = [],[],[]
    results = defaultdict(dict)
    for seed in SEEDS:
        model,vsm,reader,t = models(data,targets,seed)
        ctx = Context(model)
        for arm in CASES:
            mem = split_vote(vsm,reader,pages,arm) if arm=='split_page' else fuse(vsm,reader,arm)
            pred = predict_views(model,ctx,data,targets,mem)
            if arm=='mean':
                ref = pred['single']
            else:
                verify_fixed_events(ref,pred['single'])
            for mode, values in pred.items():
                file = FOLDER/str(seed)/arm/(mode+'.json')
                save(file,values)
                values = load(file)
                assert set(values)==set(targets)
                total,by_page = score(data.rows,values,data.gold,t)
                assert len(by_page)==30
                results[arm,mode][seed] = by_page
                info = dict(seed=seed,arm=arm,mode=mode)
                totals.append({**info,**total,'hash':sha(file),'empty':sum(not any(e[0]>=t for e in v) for v in values.values())})
                records.extend({**info,'page':p,**by_page[p]} for p in keys)
                print(seed,arm,mode,total['event_f1'],flush=True)
    assert len(records)==720 and len({r['reference'] for r in totals})==1
    draws = np.random.default_rng(203152).integers(30,size=(10000,30))
    for mode in ('single','shift'):
        stats = {arm:paired_stats(results[arm,mode],keys,draws) for arm in CASES}
        for arm in ('split','split_page'):
            for control in CASES:
                if control==arm:
                    continue
                pairs.append(dict(mode=mode,arm=arm,control=control,f1=stats[arm][0].mean(),
                                  baseline=stats[control][0].mean(),**differences(stats[arm],stats[control])))
    for name,values in [('results',totals),('pages',records),('paired',pairs)]:
        sc.table(FOLDER/(name+'.csv'),values)
    print('DONE',totals[0]['reference'],sum(r['empty'] for r in totals))

if __name__=='__main__':
    run()
