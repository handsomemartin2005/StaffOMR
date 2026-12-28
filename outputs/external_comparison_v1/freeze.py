import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
W=ROOT/".local-tools/external-comparison-models"
SEL=ROOT/"outputs/staff_query_ten/selective_base"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
def load(p):return json.loads(p.read_bytes())
def raw(model,r):return D/"raw"/model/r["id"]
if __name__=="__main__":
    rows=[]
    for page in load(ROOT/"outputs/ten_per_dataset/manifest.json")["pages"]:
        ds=page["dataset"]
        if ds=="DeepScoresV2":continue
        for r in page["items"]:
            assert all(sha(ROOT/r[k])==r[k+"_sha256"] for k in ("image","reference"))
            name=Path(r["image"]).stem
            cache=list((SEL/"predictions"/ds).glob("*/"+name+".json"))
            if len(cache)>1:cache=[p for p in cache if load(p)["item"]["image_sha256"]==r["image_sha256"]]
            assert len(cache)==1
            models=["A","B1","S"]
            if ds in ("OLiMPiC","Debussy"):models+=["Zeus-OLiMPiC"]
            if ds in ("GrandStaff-LMX","Debussy"):models+=["Zeus-GrandStaff"]
            if ds in ("FP-GrandStaff","Polish Scores"):models+=["SMT","page-omr"]
            rows.append(dict(**r,id=f"i{len(rows):03}",page=page["page"],dataset=ds,unit=page["unit"],cache=str(cache[0].relative_to(ROOT)),document=(Path(r["image"]).parent.name if ds=="OLiMPiC" else page["page"].split("_f")[0] if ds=="Debussy" else page["page"]),models=models))
    for r in rows:r["smoke"]=r["id"] in [z["id"] for z in rows if z["dataset"]==r["dataset"]][:2]
    save(D/"manifest.json",rows)
    save(D/"protocol.json",dict(role="B1 main, A baseline, S selective",split="development/regression",event="written semitone (enharmonic equivalent), rational quarter duration, separate chord pitches and tied notes, grace distinguished at zero duration, exclude print-object=no, no invisible spacer inferred; malformed or empty output counted as empty; micro match per image",ned="musicdiff 6.0 Default (no Voicing); macro OMR-NED over scorable inputs and coverage; MUSCIMA++ has no complete MusicXML",system="OLiMPiC synthetic available; GrandStaff-LMX excerpts; Debussy two separately identified Zeus checkpoints",page="SMT and page-omr on FP-GrandStaff and Polish",historical="selective_base/regression_summary.csv",smt_revision="6f8d5c093d218a71117ef51492efc2952adcc217",page_revision="7288d08f80ea652f0368b2ec8bfea0ca87dbdcb6",rule=load(SEL/"rule.json"),A_weights=load(SEL.parent/"repair_v1/frozen_adaptive.json"),anchors=sha(SEL/"replay_hashes.json"),reviewed_reference=sha(SEL/"reference_consistency_audit.csv")))

