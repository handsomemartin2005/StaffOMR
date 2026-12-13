from __future__ import annotations
import json
import re
from collections import Counter,defaultdict
from rebuttal_common import OUT,ROOT,manifest,read_json,relative,sha256,write_csv,write_json
from rebuttal_metrics import edit_counts,kern_events,kern_measure_onset_tokens,measure_onset_tokens,xml_root


def main():
    path=OUT/"B2/per_item_results.json"
    rows=read_json(path)
    backup=OUT/"A2/pre_native_structure_per_item.json"
    if not backup.exists():
        write_json(backup,rows)
    inputs={i["item_id"]:i for i in manifest()}
    audits=[]
    lmx_sources={
        ("olimpic","rigor"):"outputs/ijcv_repro/unified_transfer_olimpic_test200/staff.predicted.lmx",
        ("olimpic","zeus"):"outputs/ijcv_repro/unified_transfer_olimpic_test200/zeus.predicted.lmx",
        ("polish","zeus"):"outputs/ijcv_repro/zeus_grandstaff_on_polish_test24/polish_test24_image_only-test.predicted.lmx",
        ("debussy","zeus"):"outputs/ijcv_repro/zeus_grandstaff_on_debussy_transfer24/debussy-omr-transfer24-test.predicted.lmx"}
    hashes={}
    for row in rows:
        item=inputs[row["item_id"]]
        dataset,sample,method=row["dataset"],row["sample_id"],row["method"]
        folder=OUT/"B2/adapted"/dataset/sample
        if dataset=="polish":
            text=(ROOT/item["gold"]).read_text(encoding="utf-8")
            gold=kern_measure_onset_tokens(text)
            events,_=kern_events(text)
            assert sum(t.startswith("event:") for t in gold)==len(events)
        else:
            gold=measure_onset_tokens(xml_root(folder/"reference.musicxml"))
        row.setdefault("musicxml_conversion_status",row["structure_status"])
        sources=json.loads(row["sources"])
        if (dataset,method) in lmx_sources:
            source=lmx_sources[(dataset,method)]
            row["sources"]=json.dumps([source])
            sources=[source]
            row["source_line_1based"]=int(sample.split("_")[2] if dataset=="olimpic" else sample.split("_")[1])+1
        row["source_sha256"]=json.dumps({source:hashes.setdefault(source,sha256(ROOT/source)) for source in sources})
        predicted=[]
        if method=="smt":
            try:
                text=(ROOT/sources[0]).read_text(encoding="utf-8")
                predicted=kern_measure_onset_tokens(text)
                content,_=kern_events(text)
                assert sum(t.startswith("event:") for t in predicted)==len(content)
                row["structure_status"]="success_native_timing" if predicted else "empty_native_output"
                row["native_structure_error"]=""
            except Exception as exc:
                row["structure_status"]="invalid_native_timing"
                row["native_structure_error"]=f"{type(exc).__name__}: {exc}"
        elif method=="audiveris":
            ordered=sorted(sources,key=lambda s:[int(x) if x.isdigit() else x for x in re.split(r"(\d+)",s)])
            for j,source in enumerate(ordered):
                if j:
                    predicted.append("score_segment_boundary")
                predicted.extend(measure_onset_tokens(xml_root(ROOT/source)))
        elif (folder/f"{method}.musicxml").exists():
            predicted=measure_onset_tokens(xml_root(folder/f"{method}.musicxml"))
        metric=edit_counts(gold,predicted)
        row.update({f"measure_onset_{key}":value for key,value in metric.items()})
        audits.append({"item_id":row["item_id"],"method":method,"reference_format":"native_ekern_timing" if dataset=="polish" else "musicxml","reference_events":sum(t.startswith("event:") for t in gold),"prediction_structure_status":row["structure_status"],"musicxml_conversion_status":row["musicxml_conversion_status"],"native_error":row.get("native_structure_error","")})
    write_json(path,rows)
    write_csv(OUT/"B2/per_item_results.csv",rows)
    write_csv(OUT/"A2/structure_audit.csv",audits)
    payload=read_json(OUT/"B2/summary.json")
    for summary in payload["summaries"]:
        group=[r for r in rows if r["dataset"]==summary["dataset"] and r["method"]==summary["method"]]
        summary["measure_onset_error_percent"]=100*sum(r["measure_onset_edit_cost"] for r in group)/sum(r["measure_onset_gold_tokens"] for r in group)
        summary["structure_statuses"]=dict(Counter(r["structure_status"] for r in group))
        summary["musicxml_conversion_statuses"]=dict(Counter(r["musicxml_conversion_status"] for r in group))
    payload["structure_adapter"]="Native eKern spine timing for Polish references and SMT outputs; MusicXML for other formats. Grace duration zero for timing; no voice/staff labels in sequence metric. All native event atoms preserved."
    write_json(OUT/"B2/summary.json",payload)
    write_csv(OUT/"B2/summary.csv",payload["summaries"])
    write_json(OUT/"A2/structure_protocol.json",{"metric":"measure/onset sequence edit error","definition":"Ordered ordinal measure boundary, rational onset marker, lexically ordered pitch-duration events at each onset. Edit cost divided by gold token count. Can exceed 100% for insertions.","kern":"direct spine-clock parser for splits/joins/exchanges/termination, explicit written accidental tokens, no global repair of malformed widths; grace events have zero time duration","musicxml":"reads divisions, backup, forward and chord markers across all parts; grace duration zero; segment boundaries for multi-score exports","scope":"rhythmic order and measure structure, not voice/staff identity or official SER/TEDn","failure":"invalid native timing -> empty structure prediction, full reference denominator retained; valid content still scored independently","polish_reference":"24/24 references verified to retain all 10121 native event atoms; music21 conversion is not used as structure GT after round-trip audit"})
    print([(s["dataset"],s["method"],s["measure_onset_error_percent"],s["structure_statuses"]) for s in payload["summaries"]],flush=True)


if __name__=="__main__":
    main()
