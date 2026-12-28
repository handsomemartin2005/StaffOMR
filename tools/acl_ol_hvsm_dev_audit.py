"""Independent score audit for the frozen 30-work OLiMPiC dev panel."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import acl_rescore as sc
from acl_cohorts import ROOT, OL, SEEDS, load, sha, validate, save
from acl_ol_hvsm_dev import FOLDER, CASES, freeze
from acl_ol_hvsm_sum_page import OUT
from acl_ol_hvsm_audit import paired_stats, differences

ARMS = CASES + ('sum_page',)
MODES = ('single','shift')
RAW = ('matches','predicted','reference','pitch_matches','duration_matches','edit','tokens','failed','empty','capped','conversion_failed','inputs')


def audit():
    manifest = load(FOLDER/'manifest.json')
    assert manifest['runner'] == sha(ROOT/'tools/acl_ol_hvsm_dev.py')
    rows = freeze()
    assert len(rows)==116 and len({r['page'] for r in rows})==30
    assert all(validate(r) is None for r in rows)
    sc.R.update({r['id']:r for r in rows})
    ids = {r['id'] for r in rows}
    page_of = {r['id']:r['page'] for r in rows}
    keys = sorted(set(page_of.values()))
    draws = np.random.default_rng(203152).integers(len(keys),size=(10000,len(keys)))
    totals, page_records, summaries, paired = [], [], [], []
    stats = {}
    for arm in ARMS:
        stats[arm] = {}
        for mode in MODES:
            by_seed = {}
            seed_means = []
            for seed in SEEDS:
                if arm == 'sum_page':
                    folder = OUT/str(seed)/'dev30'
                    protocol = OUT/'protocol.json'
                else:
                    folder = FOLDER/str(seed)/arm
                    protocol = FOLDER/'manifest.json'
                pred_path = folder/(mode+'.json')
                assert pred_path.exists(),pred_path
                pred = load(pred_path)
                assert set(pred)==ids
                if arm=='sum_page':
                    score_record=load(folder/'score.json')
                    assert score_record['protocol']==sha(protocol)
                    assert score_record[mode]['hash']==sha(pred_path)
                    threshold=score_record['threshold']
                else:
                    threshold=.25
                rec=sc.rescore(pred,OL,threshold=threshold,dev=True)
                assert not rec['failures'] and len(rec['pages'])==len(ids)
                grouped=defaultdict(Counter)
                for sample, item in rec['pages'].items():
                    assert sample in page_of
                    page=page_of[sample]
                    grouped[page].update({k:int(item[k]) for k in RAW})
                assert set(grouped)==set(keys)
                page_counts={}
                for page in keys:
                    assert grouped[page]['inputs']>0
                    page_counts[page]=sc.flatten(grouped[page])
                    page_records.append(dict(seed=seed,arm=arm,mode=mode,page=page,systems=grouped[page]['inputs'],**page_counts[page]))
                total=Counter()
                for count in grouped.values(): total.update(count)
                flat=sc.flatten(total)
                assert flat['reference']==7160 and flat['inputs']==116
                totals.append(dict(seed=seed,arm=arm,mode=mode,**flat,sha256=sha(pred_path)))
                by_seed[seed]=page_counts
                seed_means.append(flat['event_f1'])
            stats[arm][mode]=paired_stats(by_seed,keys,draws)
            summaries.append(dict(arm=arm,mode=mode,event_f1=float(np.mean(seed_means)),event_f1_sd=float(np.std(seed_means,ddof=1)),
                                  pitch_f1=float(np.mean([r['pitch_f1'] for r in totals[-3:]])),
                                  duration_f1=float(np.mean([r['duration_f1'] for r in totals[-3:]])),
                                  ser=None))
            print(arm,mode,[(k,round(summaries[-1][k],3)) for k in ('event_f1','pitch_f1','duration_f1')],flush=True)
    for mode in MODES:
        for arm in ('split','split_page'):
            for control in ('mean','sum','split','split_page','sum_page'):
                if arm==control: continue
                paired.append(dict(mode=mode,arm=arm,control=control,**differences(stats[arm][mode],stats[control][mode])))
    assert len(totals)==len(ARMS)*len(MODES)*len(SEEDS)
    assert len(page_records)==len(ARMS)*len(MODES)*len(SEEDS)*30
    assert all(r['empty']==0 and r['failed']==0 and r['conversion_failed']==0 for r in totals)
    for name, data in [('results',totals),('pages',page_records),('summary',summaries),('paired',paired)]:
        sc.table(OUT/(name+'.csv'),data)
    save(OUT/'audit.json',dict(trials=len(totals),page_records=len(page_records),works=30,systems=116,
        empty=sum(r['empty'] for r in totals),failed=sum(r['failed'] for r in totals),conversion_failed=sum(r['conversion_failed'] for r in totals),
        audit=sha(Path(__file__)),manifest=sha(FOLDER/'manifest.json'),post_hoc=True))
    print('AUDIT PASS',len(totals),len(page_records))

if __name__=='__main__': audit()
