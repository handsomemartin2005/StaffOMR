"""Count event and rest matches per image, and summarize by local dataset and split."""
import argparse
import json
from collections import Counter, defaultdict
from evaluate_all_local import DEST, ROOT, projected, reference, save, score, symbol_keys
from score_cycle_evaluate import write_csv

METHODS=("base","full_header","key_only")


def summarize(partial=False):
    manifest=json.loads((DEST/"manifest.json").read_bytes())
    groups=defaultdict(Counter)
    units=defaultdict(set)
    rows=[]
    for r in manifest:
        ds=r["dataset"]
        pred=DEST/"predictions"/ds/(r["sample"]+".json")
        if partial and not pred.exists():
            continue
        values=json.loads(pred.read_bytes())
        attr=values["events"]
        cache=DEST/"references"/ds/(r["sample"]+".json")
        if cache.exists():
            c=json.loads(cache.read_bytes())
            gold=Counter({(p,d):n for p,d,n in c["events"]}) if c["events"] is not None else None
            keys=c["keys"]
        else:
            gold,keys=reference(r)
            if r["format"]=="symbols":
                keys=symbol_keys(r,values["headers"])
            if r["format"]=="ekern" and len(keys)==1:
                keys*=len(values["headers"])
            if ds.startswith("Song-"):
                if len(set(keys))==1:
                    keys=keys[:1]*len(values["headers"])
            save(cache,dict(keys=keys,events=None if gold is None else [[p,d,n] for (p,d),n in gold.items()]))
        head_pairs=list(zip(values["headers"],keys)) if len(keys)==len(values["headers"]) else []
        for j,m in enumerate(METHODS):
            cnt=score(gold,[(e[3+j],e[6]) for e in attr]) if gold is not None else {}
            cnt.update(images=1,keys=sum(k is not None for h,k in head_pairs),key_correct=sum(h==k for h,k in head_pairs if k is not None))
            rows.append(dict(dataset=ds,split=r["split"],sample=r["sample"],unit=r["unit"],method=m,**cnt))
            for split in {r["split"],"all"}:
                k=(ds,split,m)
                groups[k].update(cnt)
                units[k].add(r["unit"])
    def write(name,data):
        fields=dict.fromkeys(k for d in data for k in d)
        write_csv(DEST/name,[{k:r.get(k,"") for k in fields} for r in data])
    sums=[]
    for (ds,split,m),c in groups.items():
        vals=dict(dataset=ds,split=split,method=m,units=len(units[ds,split,m]),**c)
        if "gold" in c:
            den=c["pred"]+c["gold"]
            vals.update({metric+"_f1":200*c[col]/den if den else 0 for metric,col in [("event","joint"),("pitch","pitch"),("duration","duration")]})
            vals["event_recall"]=100*c["joint"]/c["gold"] if c["gold"] else 0
        sums.append(vals)
    write("per_image.csv",rows)
    write("summary.csv",sums)
    print([(s["dataset"],s["images"],round(s.get("event_f1",0),2)) for s in sums if s["split"]=="all" and s["method"]=="full_header"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    summarize(parser.parse_args().partial)
