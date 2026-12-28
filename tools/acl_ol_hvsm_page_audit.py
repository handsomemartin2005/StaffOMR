"""Post-hoc paired summary across frozen panels and the separately sampled dev set."""
import csv
import json
from pathlib import Path
import numpy as np
from acl_cohorts import D, SEEDS, load, save, sha
from acl_ol_hvsm_gate import EXP

SP = EXP/'sum_page'
DEV = EXP/'dev30'
RAW = ('matches','predicted','reference')


def stat_from_pages(per_seed, keys, draws):
    x=np.array([[[int(per_seed[s][p][k]) for k in RAW] for p in keys] for s in SEEDS])
    def f(a): return 200*a[...,0]/(a[...,1]+a[...,2])
    return f(x.sum(1)), f(x[:,draws].sum(2)).mean(0), f(x).mean(0)


def summarize(panel, data, arms, comparisons, posthoc=True):
    keys=sorted({p for s in SEEDS for p in data[arms[0]][s]})
    draws=np.random.default_rng(203152).integers(len(keys),size=(10000,len(keys)))
    stats={a:stat_from_pages(data[a],keys,draws) for a in arms}
    out=[]
    for a,b in comparisons:
        av,ab,aw=stats[a];bv,bb,bw=stats[b]
        ci=np.percentile(ab-bb,[2.5,97.5])
        row=dict(panel=panel,n_works=len(keys),arm=a,control=b,delta=float((av-bv).mean()),
                 ci_low=float(ci[0]),ci_high=float(ci[1]),wins=int((aw>bw).sum()),
                 ties=int((aw==bw).sum()),losses=int((aw<bw).sum()),post_hoc=posthoc)
        out.append(row)
        print(row,flush=True)
    return out


def read_primary(panel, arms, mode):
    data={}
    for arm in arms:
        data[arm]={}
        for seed in SEEDS:
            if arm=='sum_page':
                rec=load(SP/str(seed)/panel/'score.json')
            else:
                rec=load(EXP/str(seed)/arm/panel/'score.json')
            path=(SP/str(seed)/panel/(mode+'.json') if arm=='sum_page'
                  else EXP/str(seed)/arm/panel/(mode+'.json'))
            assert sha(path)==rec[mode]['hash']
            data[arm][seed]=rec[mode]['pages']
    return data


def read_dev(mode):
    records={}
    for path in (DEV/'pages.csv',SP/'pages.csv'):
        if not path.exists():
            continue
        with path.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                if row['mode']==mode:
                    key=(row['arm'],int(row['seed']))
                    records.setdefault(key,{})[row['page']]={k:int(row[k]) for k in RAW}
    return records


def main():
    out=[]
    for panel,arms,comparisons in [
       ('main',['mean','sum','split','split_page','sum_page'],[('split_page','mean'),('split_page','sum'),('split_page','split'),('split_page','sum_page'),('sum_page','sum')]),
       ('extra',['mean','sum','split','split_page','sum_page'],[('split_page','mean'),('split_page','sum'),('split_page','split'),('split_page','sum_page'),('sum_page','sum')])]:
        for mode in ('single','shift'):
            data=read_primary(panel,arms,mode)
            out += summarize(panel+'_'+mode,data,arms,comparisons)
    for mode in ('single','shift'):
        available=read_dev(mode)
        arms=['mean','sum','split','split_page','sum_page']
        data={a:{s:available[a,s] for s in SEEDS} for a in arms}
        out+=summarize('dev30_'+mode,data,arms,[('split_page','mean'),('split_page','sum'),('split_page','sum_page'),('sum_page','sum'),('split','sum')])
    path=EXP/'paired_hvsm_summary.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    save(EXP/'paired_hvsm_summary_audit.json',dict(rows=len(out),works={'main':10,'extra':50,'dev30':30},
         bootstrap=10000,seed=203152,source='seed-specific cached page counts',script=sha(Path(__file__))))

if __name__=='__main__':main()
