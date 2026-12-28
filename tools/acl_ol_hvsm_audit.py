"""Recompute event and sequence scores. Compare methods on identical pages."""
import csv
import time
from pathlib import Path
import numpy as np
import acl_rescore as sc
from acl_cohorts import ROOT, D, OL, SEEDS, load, save, sha, validate
from acl_score_zeus_replication import score
from acl_ol_hvsm_gate import EXP, protocol, RESULT, DEST, ARMS as INITIAL
from acl_ol_hvsm_split import FOLLOW, config

ARMS = INITIAL + FOLLOW

MODES = ('single', 'shift')
METRICS = ('event_f1', 'pitch_f1', 'duration_f1', 'ser')
COUNTS = ('matches','predicted','reference','pitch_matches','duration_matches')


def paired_stats(rows, keys, draws):
    a = np.array([[[rows[s][p][k] for k in COUNTS[:3]] for p in keys] for s in SEEDS])
    def f(z):
        return 200*z[...,0]/(z[...,1]+z[...,2])
    return f(a.sum(1)), f(a[:,draws].sum(2)).mean(0), f(a).mean(0)


def differences(candidate, control):
    a, b, c = candidate
    x, y, z = control
    lo, hi = np.percentile(b-y, [2.5,97.5])
    return dict(delta=(a-x).mean(), lo=lo, hi=hi, wins=int((c>z).sum()),
                ties=int((c==z).sum()), losses=int((c<z).sum()),
                **{str(seed):v for seed,v in zip(SEEDS,a-x)})


def verify_fixed_events(original, pred):
    # Four-view merging groups pitch-duration pairs, so only require this
    # stronger invariance test on the raw (unmerged) view.
    for i, events in pred.items():
        assert len(events) == len(original[i])
        for a,b in zip(events,original[i]):
            assert a[0]==b[0] and a[2:6]==b[2:6]
            assert a[6][:4]==b[6][:4] and a[6][6:]==b[6][6:]


def audit():
    cfg = load(EXP/'protocol.json')
    assert cfg == protocol()
    assert load(EXP/'followup.json') == config()
    deadline = time.monotonic()+480
    assert sc.M['frozen'] == sha(ROOT/'outputs/ten_per_dataset/manifest.json')
    ids = {'main': sc.M['tests'][OL], 'extra': []}
    for r in load(D/'replication/manifest.json')['rows']:
        assert sha((ROOT/r['reference']).with_suffix('.lmx')) == r['lmx_sha256']
        sc.R[r['id']] = r
        ids['extra'].append(r['id'])
    for i in ids['main']+ids['extra']:
        validate(sc.R[i])
    with (RESULT/'results.csv').open(encoding='utf-8-sig') as f:
        previous = {(r['panel'],r['mode'],r['arm'],int(r['seed'])):r for r in csv.DictReader(f)}
    pages, totals, summary, paired, drift = [], [], [], [], []
    for panel, items in ids.items():
        keys = sorted({sc.R[i]['page'] for i in items})
        n = len(keys)
        assert (n,len(items)) == ((10,34) if panel=='main' else (50,191))
        draws = np.random.default_rng(203152).integers(n,size=(10000,n))
        for mode in MODES:
            stats, reference = {}, {}
            for arm in ARMS:
                rows = {}
                for s in SEEDS:
                    path = EXP/str(s)/arm/panel
                    while not (path/'score.json').exists() and time.monotonic()<deadline:
                        time.sleep(3)
                    rec = load(path/'score.json')
                    assert rec['protocol'] == sha(EXP/('followup.json' if arm in FOLLOW else 'protocol.json'))
                    assert rec['threshold'] == load(DEST/str(s)/'training.json')['threshold']
                    file = path/(mode+'.json')
                    assert sha(file) == rec[mode]['hash']
                    pred = load(file)
                    assert set(pred)==set(items)
                    if mode == 'single':
                        if arm == 'mean':
                            reference[s] = pred
                        else:
                            verify_fixed_events(reference[s],pred)
                    t = rec['threshold']
                    out = sc.rescore(pred,OL,threshold=t) if panel=='main' else score(pred,t)
                    rows[s] = out['pages']
                    assert all(rows[s][p][k]==rec[mode]['pages'][p][k] for p in keys for k in COUNTS)
                    if arm in cfg['controls']:
                        prev = previous[panel,mode,arm,s]
                        drift.append(abs(out['total']['event_f1']-float(prev['event_f1'])))
                    info = dict(panel=panel,mode=mode,arm=arm,seed=s)
                    totals.append({**info,**out['total'],'sha256':sha(file)})
                    pages.extend({**info,'page':p,**rows[s][p]} for p in keys)
                stats[arm] = paired_stats(rows,keys,draws)
                row = dict(panel=panel,mode=mode,arm=arm)
                for metric in METRICS:
                    v = [r[metric] for r in totals[-len(SEEDS):]]
                    row[metric],row[metric+'_sd'] = np.mean(v),np.std(v,ddof=1)
                summary.append(row)
                print(panel,mode,arm,*(round(row[m],3) for m in METRICS),flush=True)
            for arm in ARMS[2:]:
                for control in ARMS:
                    if arm==control:
                        continue
                    paired.append(dict(panel=panel,mode=mode,arm=arm,control=control,
                                       **differences(stats[arm],stats[control])))
    assert len(totals)==len(ARMS)*12 and len(pages)==len(ARMS)*360
    for name, records in [('pages',pages),('results',totals),('paired',paired),('summary',summary)]:
        sc.table(EXP/(name+'.csv'),records)
    record = dict(trials=len(totals),page_records=len(pages),empty=sum(r['empty'] for r in totals),
                  failures=sum(r['failed']+r['conversion_failed'] for r in totals),
                  controls=len(drift),max_control_drift=max(drift),audit=sha(Path(__file__)),
                  protocol=sha(EXP/'protocol.json'),followup=sha(EXP/'followup.json'))
    save(EXP/'audit.json',record)
    print(record)

if __name__=='__main__':
    audit()
