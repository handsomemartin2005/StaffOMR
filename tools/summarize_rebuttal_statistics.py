from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
import numpy as np
import Levenshtein
from rebuttal_common import OUT, ROOT, manifest, read_json, record_state, write_csv, write_json
from rebuttal_metrics import aggregate_counts, multiset_counts, musicxml_element_events, xml_root


def f1(array):
    return 200*array[...,0]/np.maximum(1,array[...,1]+array[...,2])


def paired_bootstrap(left,right,group_key):
    assert {r["item_id"] for r in left}=={r["item_id"] for r in right}
    order=sorted(set(group_key(r) for r in left))
    arrays=[]
    for rows in (left,right):
        grouped={group:np.zeros(3,dtype=np.int64) for group in order}
        for row in rows:
            grouped[group_key(row)]+=np.array([row["matches"],row["predicted"],row["gold"]])
        arrays.append(np.stack([grouped[g] for g in order]))
    rng=np.random.default_rng(20261025)
    indices=rng.integers(0,len(order),size=(10000,len(order)))
    a,b=[f1(v[indices].sum(axis=1)) for v in arrays]
    delta=a-b
    return {"resampling_groups":len(order),"bootstrap_repetitions":10000,"seed":20261025,"left_f1":float(f1(arrays[0].sum(axis=0))),"right_f1":float(f1(arrays[1].sum(axis=0))),"delta":float(f1(arrays[0].sum(axis=0))-f1(arrays[1].sum(axis=0))),"left_ci95_low":float(np.quantile(a,.025)),"left_ci95_high":float(np.quantile(a,.975)),"delta_ci95_low":float(np.quantile(delta,.025)),"delta_ci95_high":float(np.quantile(delta,.975))}


def main():
    rows=read_json(OUT/"B2/per_item_results.json")
    boot=[]
    for dataset in ("polish","debussy","olimpic"):
        left=[r for r in rows if r["dataset"]==dataset and r["method"]=="rigor"]
        for method in ("smt","zeus","audiveris"):
            right=[r for r in rows if r["dataset"]==dataset and r["method"]==method]
            if not right:
                continue
            unit="source_score" if dataset=="olimpic" else "source_document" if dataset=="debussy" else "page_image"
            boot.append({"experiment":"main","dataset":dataset,"left":"rigor","right":method,"resampling_unit":unit,**paired_bootstrap(left,right,lambda r:r["document_id"] if dataset!="polish" else r["sample_id"])})
    for job in ("B3","B4","B5"):
        path=OUT/job/"per_item_results.json"
        if not path.exists():
            continue
        variants=read_json(path)
        for row in variants:
            row["item_id"]=f"debussy/{row['sample_id']}"
        full=[r for r in variants if r["variant"]=="full"]
        for name in sorted({r["variant"] for r in variants}-{"full"}):
            variant=[r for r in variants if r["variant"]==name]
            boot.append({"experiment":job,"dataset":"debussy","left":"full","right":name,"resampling_unit":"one system crop per distinct source document",**paired_bootstrap(full,variant,lambda r:r["sample_id"])})
    canonical=read_json(OUT/"A2/canonical_grace_per_item.json")
    for method in ("smt","zeus","audiveris"):
        left=[r for r in canonical if r["dataset"]=="polish" and r["method"]=="rigor"]
        right=[r for r in canonical if r["dataset"]=="polish" and r["method"]==method]
        boot.append({"experiment":"harmonized_zero_time_grace","dataset":"polish","left":"rigor","right":method,"resampling_unit":"page_image",**paired_bootstrap(left,right,lambda r:r["sample_id"])})
    write_csv(OUT/"B8/bootstrap_summary.csv",boot)
    write_json(OUT/"B8/bootstrap_summary.json",{"note":"Pointwise percentile intervals; paired count-level resampling recomputes micro-F1. Polish page-level grouping because work/source grouping is not available; Debussy document IDs need not be distinct musical works. No multiple-comparison claims.","results":boot})
    failures=Counter((r["dataset"],r["method"],r["status"],r["structure_status"]) for r in rows)
    write_csv(OUT/"A2/failure_summary.csv",[{"dataset":k[0],"method":k[1],"content_status":k[2],"structure_status":k[3],"items":v} for k,v in failures.items()])
    marginal=[]
    for method in ("rigor","zeus"):
        for projection in ("joint","pitch","duration"):
            counts=[]
            for item in manifest():
                if item["dataset"]!="olimpic":
                    continue
                folder=OUT/"B2/adapted/olimpic"/item["sample_id"]
                gold=musicxml_element_events(xml_root(folder/"reference.musicxml"))
                predicted=musicxml_element_events(xml_root(folder/f"{method}.musicxml"),implicit_rest=False)
                counts.append(multiset_counts(gold,predicted,projection if projection!="joint" else "joint"))
            marginal.append({"method":method,"projection":projection,**aggregate_counts(counts)})
    write_csv(OUT/"B8/olimpic_marginal_content.csv",marginal)
    official=read_json(OUT/"B2/olimpic_official_per_item.json")
    a={r["item_id"]:r for r in official if r["method"]=="rigor"}
    b={r["item_id"]:r for r in official if r["method"]=="zeus"}
    compare=[{"item_id":key,"rigor_event_f1":a[key]["event_f1"],"zeus_event_f1":b[key]["event_f1"],"rigor_SER":a[key]["SER"],"zeus_SER":b[key]["SER"],"rigor_TEDn":a[key]["TEDn"],"zeus_TEDn":b[key]["TEDn"],"tedn_advantage":b[key]["TEDn"]-a[key]["TEDn"]} for key in a]
    write_csv(OUT/"B8/olimpic_metric_comparison.csv",compare)
    discordant=[r for r in compare if r["rigor_event_f1"]<r["zeus_event_f1"] and r["rigor_TEDn"]<r["zeus_TEDn"]]
    picked=[max(discordant,key=lambda r:r["tedn_advantage"])] if discordant else []
    if len(discordant)>1:
        picked.append(sorted(discordant,key=lambda r:r["tedn_advantage"])[len(discordant)//2])
    source={"rigor":(ROOT/"outputs/ijcv_repro/unified_transfer_olimpic_test200/staff.predicted.lmx").read_text(encoding="utf-8").splitlines(),"zeus":(ROOT/"outputs/ijcv_repro/unified_transfer_olimpic_test200/zeus.predicted.lmx").read_text(encoding="utf-8").splitlines()}
    durations={"1024th","512th","256th","128th","64th","32nd","16th","eighth","quarter","half","whole","breve","long","maxima","dot"}
    def family(t):
        return "pitch" if re.fullmatch(r"[A-G]\d",t) else "rhythm" if t in durations or re.fullmatch(r"\d+in\d+",t) else "rest" if t.startswith("rest") else "structure_notation"
    family_rows=[]
    for case in picked:
        sample=case["item_id"].split("/")[1]
        idx=int(sample.split("_")[2])
        gold=(ROOT/"data/ijcv_samples/olimpic-test200-flat"/f"{sample}.lmx.txt").read_text(encoding="utf-8").strip()
        case["gold_lmx"]=gold
        for method in ("rigor","zeus"):
            pred=source[method][idx]
            case[method+"_lmx"]=pred
            for fam in ("pitch","rhythm","rest","structure_notation"):
                g=[t for t in gold.split() if family(t)==fam]
                p=[t for t in pred.split() if family(t)==fam]
                family_rows.append({"item_id":case["item_id"],"method":method,"token_family":fam,"gold":len(g),"predicted":len(p),"filtered_sequence_edits":Levenshtein.distance(g,p)})
    write_json(OUT/"B8/olimpic_metric_cases.json",{"selection":"TEDn better but Event-F1 lower than Zeus; largest TEDn advantage and median advantage in this explicit diagnostic subset","discordant_count":len(discordant),"cases":picked,"interpretation":"Filtered token-family distances are diagnostic and do not sum to overall SER; exact pitch-duration joint matching differs from partial notation/token edits."})
    write_csv(OUT/"B8/olimpic_case_token_families.csv",family_rows)
    record_state("B8","statistics_computed",comparisons=len(boot),stage_diagnostics="shared relation labels in X1; OLiMPiC marginal/case diagnostics computed")
    print(json.dumps({"main_comparisons":boot[:8],"marginal":marginal,"discordant_examples":len(discordant)},indent=2),flush=True)


if __name__=="__main__":
    main()
