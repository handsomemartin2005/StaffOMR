from __future__ import annotations
import json
from collections import defaultdict
from rebuttal_common import OUT,ROOT,manifest,read_json,write_csv,write_json
from rebuttal_metrics import aggregate_counts,kern_events,multiset_counts,musicxml_element_events,semantics_events,xml_root


def main():
    rows=read_json(OUT/"B2/per_item_results.json")
    items={i["item_id"]:i for i in manifest()}
    new=[]
    for row in rows:
        item=items[row["item_id"]]
        gold=kern_events((ROOT/item["gold"]).read_text(encoding="utf-8"),grace_zero=True)[0] if row["dataset"]=="polish" else musicxml_element_events(xml_root(ROOT/item["gold"]))
        sources=json.loads(row["sources"])
        if row["method"]=="smt":
            predicted=kern_events((ROOT/sources[0]).read_text(encoding="utf-8"),grace_zero=True)[0]
        elif row["method"]=="rigor" and row["dataset"] in {"polish","debussy"}:
            predicted=semantics_events(ROOT/sources[0])
        elif row["method"]=="audiveris":
            predicted=[e for source in sources for e in musicxml_element_events(xml_root(ROOT/source))]
        else:
            predicted=musicxml_element_events(xml_root(OUT/"B2/adapted"/row["dataset"]/row["sample_id"]/f"{row['method']}.musicxml"),implicit_rest=False)
        counts=multiset_counts(gold,predicted)
        new.append({"item_id":row["item_id"],"dataset":row["dataset"],"sample_id":row["sample_id"],"document_id":row["document_id"],"method":row["method"],"grace_policy":"zero_time_in_all_formats","legacy_matches":row["matches"],"legacy_f1":row["event_f1"],**counts,"event_f1":aggregate_counts([counts])["f1"]})
    groups=defaultdict(list)
    for row in new:
        groups[(row["dataset"],row["method"])].append(row)
    summary=[{"dataset":key[0],"method":key[1],"items":len(group),**aggregate_counts(group),"changed_items":sum(r["matches"]!=r["legacy_matches"] for r in group)} for key,group in groups.items()]
    write_csv(OUT/"A2/canonical_grace_per_item.csv",new)
    write_json(OUT/"A2/canonical_grace_per_item.json",new)
    write_csv(OUT/"A2/canonical_grace_summary.csv",summary)
    write_json(OUT/"A2/canonical_grace_summary.json",{"scope":"Audited alternative sets grace-note temporal duration to zero in every representation. Historical submitted projection reads written kern durations but MusicXML temporal durations. Both results are retained under named policies; all event instances and duplicate counts stay in the denominator.","results":summary})
    print(summary,flush=True)


if __name__=="__main__":
    main()
