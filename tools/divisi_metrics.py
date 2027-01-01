"""Count pooling and checks for locally generated ablation files."""
from collections import Counter
import csv
from acl_cohorts import D, load, sha

ZERO = D / "eventnet_dual/module_ablation/independent_reads"
FIELDS = ["reference", "predicted", "matches", "pitch_matches", "duration_matches"]


def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def verified(base,prefix=''):
    done=load(base/(prefix+'complete.json'))
    for key in ['scores','protocol','pages']:
        if key in done:
            path=base/(prefix+key+('.json' if key=='protocol' else '.csv'))
            assert sha(path)==done[key],path
    return rows(base/(prefix+'scores.csv'))


def add(records):
    c=Counter()
    for r in records:
        for f in FIELDS+['edit','tokens']:
            if f in r:c[f]+=int(r[f])
    n=c['reference']+c['predicted']
    for key,col in [('event','matches'),('pitch','pitch_matches'),('duration','duration_matches')]:
        c[key+'_f1']=200*c[col]/n
    if 'tokens' in c:c['ser']=100*c['edit']/c['tokens']
    return dict(c)
