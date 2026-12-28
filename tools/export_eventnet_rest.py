"""Build anonymized paired note/rest counts. Never export scores, predictions or weights."""
from collections import Counter,defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile

from export_eventnet_improvement import (DATA,ROOT,OUT,TEST,DEV,EVENT,rows,group,digest_table,index,
                                         metrics,sha,load,numbers,total,rc)
import recount_rests as rr
sys.path.insert(0,str(ROOT/"outputs/five_domain_transfer"))
from score_folds import read,token,counts

ZERO=DATA/"source_rests"
ADAPT=DATA/"rest_repair"
JOINT=DATA/"joint_rests"
SCORE=DATA/"supplement/scored"
THIRD=Fraction(1,3)
PREDS=("reference","predicted","matches","pitch_matches","duration_matches",
       "inputs",*rr.REST,"gold_third","pred_third","hits_third")


def int_table(path):
    return [{k:int(v) if k!="dataset" else v for k,v in r.items()} for r in rows(path)]


def checked(path,fields):
    marker=load(path)
    for key,file in fields.items():
        assert marker[key]==sha(path.parent/file),(path,key)
    return marker


def verify_fits():
    weights={}
    protocols={}
    for source,entry,names in ((ZERO,"eventnet_source_rests",("counts","audit")),
                               (DATA/"rest_support","eventnet_rest_support",("counts","audit"))):
        checked(source/"complete.json",dict(protocol="protocol.json",labels="labels.json",
                                          **{k:k+".csv" for k in names}))
        assert load(source/"protocol.json")["driver"]==sha(ROOT/"tools"/(entry+".py"))
    for domain,root in (("source",ZERO/"training"),("target",ADAPT)):
        is_source=domain=="source"
        p="protocol.json" if is_source else "training_protocol.json"
        checked(root/"trained.json",dict(protocol=p,training="training.csv"))
        doc=load(root/p)
        entry="eventnet_source_rest_fit" if is_source else "eventnet_rest_fit"
        assert doc["driver"]==sha(ROOT/"tools"/(entry+".py"))
        assert all(sha(ROOT/"tools"/(k+".py"))==v for k,v in doc["code"].items())
        assert doc["seed"]==77142 and doc["precision"]=="highest"
        if is_source:
            assert doc["source"]==sha(ZERO/"complete.json")
            assert doc["support"]==sha(root/"support.csv") and doc["shapes"]==sha(root/"shapes.csv")
            assert doc["labels"]==sha(root/"labels.json") and len(doc["missing_renders"])==1
            assert sum(map(len,load(root/"labels.json").values()))==910
        else:
            checked(root/"trained.json",dict(support="support_counts.csv",shapes="shape_audit.csv"))
            assert doc["recovery"]==sha(DATA/"rest_support/complete.json")
            for k,meta in doc["support"].items():
                file=root/("support"+k+".json")
                assert meta["hash"]==sha(file) and sum(map(len,load(file).values()))==meta["accepted"]
        fitted=rows(root/"training.csv",4 if is_source else 12)
        for row in fitted:
            arm,recipe=row["arm"],row.get("recipe","source")
            path=root/("OLiMPiC/77142_480/"+arm+"/source" if is_source else "models/"+recipe+"/"+arm)
            assert sha(path/"selected.pt")==row["checkpoint"]
            res=load(path/"result.json")
            anchor=doc["anchors"][arm if is_source else recipe+"/"+arm]
            assert row["stream"]==anchor["stream"] and row["original"]==anchor["checkpoint" if is_source else "baseline"]
            if is_source:
                assert row["result"]==sha(path/"result.json")
                assert res["protocol_sha256"]==sha(root/p) and res["selected"]==1200
                assert res["checkpoint"]==row["checkpoint"] and res["threshold"]==float(row["threshold"])
            else:
                assert res["protocol"]==sha(root/p)
                assert {k:str(v) for k,v in res["info"].items()}==row and row["parent"]==anchor["parent"]
            weights[recipe,arm]=row
        for recipe in {r.get("recipe","source") for r in fitted}:
            block=[r for r in fitted if r.get("recipe","source")==recipe]
            assert len({(r["stream"],r.get("labels")) for r in block})==1
        protocols[domain]=dict(primary=doc["primary"],training=sha(root/"trained.json"),
            hardware=doc.get("hardware"),seed=doc["seed"],opencv=doc["opencv"],torch=doc["torch"],
            precision=doc["precision"],fits=fitted)
    assert len(weights)==16
    checked(JOINT/"trained.json",dict(protocol="training_protocol.json",training="training.csv"))
    cfg=load(JOINT/"training_protocol.json")
    assert cfg["source"]==protocols["source"]["training"] and cfg["target"]==protocols["target"]["training"]
    assert cfg["driver"]==sha(ROOT/"tools/eventnet_joint_rests.py")
    assert all(sha(ROOT/"tools"/(n+".py"))==v for n,v in cfg["code"].items())
    fitted=rows(JOINT/"training.csv",4)
    assert len({(r["stream"],r["labels"]) for r in fitted})==1
    for r in fitted:
        a=r["arm"]
        prior=weights["mixed5",a]
        assert r["parent"]==weights["source",a]["checkpoint"]
        assert cfg["anchors"][a]["target_only_recovery"]==prior["checkpoint"]
        assert all(r[k]==prior[k] for k in ("stream","target_rest_draws","original","target_tiles","source_tiles"))
        dest=JOINT/"models/mixed5"/a
        assert sha(dest/"selected.pt")==r["checkpoint"]
        meta=load(dest/"result.json")
        assert meta["protocol"]==sha(JOINT/"training_protocol.json")
        assert {k:str(v) for k,v in meta["info"].items()}==r
        weights["joint5",a]=r
    protocols["joint"]=dict(primary=cfg["primary"],design=cfg["design"],training=sha(JOINT/"trained.json"),
                             fits=fitted,seed=cfg["seed"])
    assert len(weights)==20
    return weights,protocols


def get_members(refs):
    proto=load(SCORE/"protocol.json")["code"]
    for path in (ROOT/"outputs/five_domain_transfer/score_folds.py",ROOT/"outputs/external_comparison_v1/score.py"):
        assert proto[path.name]==sha(path)
    blocks=group(load(DATA/"supplement/manifest.json")["rows"],"panel")
    dev=load(DATA/"rhythm_dev/development.json")
    assert dev["source"]==sha(DATA/"supplement/manifest.json")
    rest=load(DATA/"rhythm_dev/dev120/manifest.json")
    assert rest["dev"]==sha(DATA/"rhythm_dev/development.json")
    panels={p:blocks[p,] for p in TEST}
    panels.update(dev30=dev["dev30"],dev70=dev["dev70"],dev120=rest["rows"])
    allrows=[r for items in panels.values() for r in items]
    assert len({r["id"] for r in allrows})==len(allrows)==2931
    pages={pg:f"p{n:03d}" for n,pg in enumerate(sorted({r["page"] for r in allrows}))}
    works={w:f"w{n:03d}" for n,w in enumerate(sorted({r["work"] for r in allrows}))}
    assert len(pages)==782 and len(works)==200
    by_system,gold={},{}
    for panel,items in panels.items():
        by_system[panel]={}
        for r in items:
            path=ROOT/r["reference"]
            assert sha(path)==r["reference_sha256"] and sha(path.with_suffix(".lmx"))==r["lmx_sha256"]
            pg=pages[r["page"]]
            assert refs[pg][:2]==[panel,works[r["work"]]]
            by_system[panel][r["id"]]=pg
            gold[r["id"]]=read(path)[0]
    return by_system,gold,pages


class Original:
    def __init__(self):
        self.four=index(digest_table(DATA/"five_views","scores"),"panel","mode","arm")
        self.dev=index(digest_table(DATA/"replay_dev","scores"),"panel","mode","arm")
        self.one=index(digest_table(DATA/"replay_controls","scores"),"panel","shots","arm")
        self.scorer=sha(SCORE/"protocol.json")

    def path(self,panel,recipe,arm,setting):
        if recipe=="mixed5" and setting=="vsm4":
            return DATA/"five_views"/panel/"mixed"/(arm+".json"), self.four[panel,"mixed",arm]["predictions"]
        if panel in DEV and recipe in ("mixed5","target5"):
            mode="mixed" if recipe=="mixed5" else "target"
            row=self.dev[panel,mode,arm]
            file=(DATA/"supplement/eventnet/dev30/five"/arm/"vsm.json" if int(row["reuse"]) else
                  DATA/"replay_dev/predictions"/panel/mode/(arm+".json"))
            return file,row["predictions"]
        if recipe=="mixed5":
            row=self.one[panel,"5",arm]
            root=DATA/("replay" if int(row["reuse"]) else "replay_controls")
            return root/"predictions"/panel/arm/"mixed5/5.json",row["predictions"]
        if panel in ("dev70","dev120"):
            assert recipe=="target50" and arm in ("dual","shared")
            root=DATA/"rhythm_dev"/panel/arm
            h=load(root/"result.json")["choices"] if panel=="dev70" else load(root/"edits.json")["source"]
            return root/"hvsm4.json",h
        name={"source":"zero","target5":"five","target50":"fifty"}[recipe]
        v="hvsm4" if setting=="context" else setting
        row=load(SCORE/panel/name/arm/(v+".json"))["source"]
        assert row["protocol"]==self.scorer and float(row["threshold"])==.25
        return ROOT/row["file"],row["sha256"]

    def load(self,panel,recipe,arm,setting):
        file,digest=self.path(panel,recipe,arm,setting)
        assert digest==sha(file),file
        raw={i:[e for e in lst if e[0]>=.25] for i,lst in load(file).items()}
        if setting=="context":
            if panel in TEST:
                doc=load(DATA/"context_check"/panel/(arm+".json"))
                assert doc["source"]==digest
                edits=doc["edits"]
            else:
                root=DATA/"rhythm_context"/panel/arm
                checked(root/"complete.json",dict(edits="edits.json",pages="pages.csv"))
                edits=[e[1:] for e in load(root/"edits.json")["edits"] if e[0]=="context"]
            for i,j,old,new,prob in edits:
                e=raw[i][j]
                assert e[2]==old and {old,new}=={"1/2","1/3"} and token(e[1],e[2])[0]!="R"
                e[2]=new
        return raw


def recount_predictions(raw,tab,gold,threshold):
    assert raw.keys()==tab.keys()
    result=defaultdict(Counter)
    for i,events in raw.items():
        assert all(e[0]>=threshold for e in events)
        pred=Counter(token(e[1],e[2]) for e in events)
        g=gold[i]
        c=result[tab[i]]
        c.update(counts(pred,g))
        c["inputs"]+=1
        for k,third,v in zip(rr.REST,rc.RHYTHM[:3],(g,pred,pred&g),strict=True):
            for (pitch,duration),n in v.items():
                if pitch=="R":
                    c[k]+=n
                if duration==THIRD:
                    c[third]+=n
    return result


def originals(ledger,tab,gold):
    cached=Original()
    old={(b["split"],b["meta"]["run"]):b for b in ledger["cells"]}
    output={}
    for recipe,(_,_,_,arms,views) in rr.RECIPES.items():
        for arm in arms:
            for setting in views:
                run=rr.run_id(recipe,arm,setting)
                for split,parts in (("dev",DEV),("test",TEST)):
                    if (split,run) not in old:
                        assert split=="dev" and (recipe=="source" or
                               (recipe=="target50" and arm in ("grammar","grammar_modern")))
                        continue
                    counts0=rc.unpack(old[split,run],ledger["references"])
                    block={}
                    for panel in parts:
                        obj=cached.load(panel,recipe,arm,setting)
                        pg=recount_predictions(obj,tab[panel],gold,.25)
                        for u,c in pg.items():
                            for f in PREDS:
                                if f in counts0[u]:
                                    assert c[f]==counts0[u][f],(run,split,panel,u,f,c[f],counts0[u][f])
                            block[u]=[c[f] for f in rr.REST]
                    assert block.keys()==counts0.keys()
                    output[split,recipe,arm,setting]=block
        print("Matched prior event counts",recipe,len(output),flush=True)
    assert len(output)==46
    return output


def repaired(tab,gold,pgids,weights,previous):
    result={}
    for src,base,nscore,npage,entry,trained in (
        ("source",ZERO/"evaluation",32,3256,"eventnet_source_rest_eval",ZERO/"training"),
        ("target",ADAPT,147,16422,"eventnet_rest_eval",ADAPT),
        ("joint",JOINT,56,6256,"eventnet_joint_rests",JOINT)):
        cols=("panel","recipe","arm","setting")
        scores=index(digest_table(base,"scores"),*cols)
        pages=group(digest_table(base,"pages"),*cols)
        assert len(scores)==nscore and sum(map(len,pages.values()))==npage
        assert scores.keys()==pages.keys()
        proto=load(base/"protocol.json")
        assert proto["driver"]==sha(ROOT/"tools"/(entry+".py"))
        assert proto["trained"]==sha(trained/"trained.json")
        assert all(sha(ROOT/"tools"/(k+".py"))==v for k,v in proto["code"].items())
        digest=sha(base/"protocol.json")
        for (p,recipe,a,setting),r in scores.items():
            split="dev" if p in DEV else "test"
            name="joint5" if src=="joint" else recipe
            key=(split,name,a,setting)
            label=weights[name,a]
            checkpoint=label["checkpoint"]
            assert r["checkpoint"]==checkpoint
            t=float(label["threshold"])
            folder=base/"predictions"/p/recipe/a
            record=load(folder/"read.json")
            assert [record[k] for k in ("panel","recipe","arm","protocol","checkpoint")]==[
                p,recipe,a,digest,checkpoint]
            assert float(record.get("threshold",proto.get("threshold")))==t
            part=record["reads"][setting]
            file=folder/(setting+".json")
            assert part["sha"]==r["predictions"]==sha(file)
            recalculated=recount_predictions(load(file),tab[p],gold,t)
            block=pages[p,recipe,a,setting]
            assert len(recalculated)==len(block)==len(part["counts"])==int(r["pages"])
            c=total(block,rr.FIELDS)
            assert numbers(r,rr.FIELDS)==c
            assert all(abs(float(r[k])-v)<1e-8 for k,v in metrics(c).items())
            if key not in result:
                result[key]=dict(key=list(key),checkpoint=checkpoint,original=label["original"],threshold=t,pages=[])
            for row in block:
                pg=row["page"]
                u=pgids[pg]
                assert numbers(row,rr.FIELDS)==part["counts"][pg]
                assert numbers(row,PREDS)==numbers(recalculated[u],PREDS),(key,u)
                old=previous.get((split,recipe,a,setting),{}).get(u,[])
                result[key]["pages"].append([u,*[int(row[f]) for f in rr.FIELDS],*old])
        print("Verified prediction files and counts",src,nscore,npage,flush=True)
    for cell in result.values():
        cell["pages"].sort()
    return [result[k] for k in sorted(result)]


def export():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    weights,protocols=verify_fits()
    rr.verify_packed(DATA)
    assert all(sha(ROOT/"tools"/(name+".py"))==value for name,value in load(DATA/"packed/timing.json")["code"].items())
    ledger=OUT/"page_counts.json.gz"
    assert sha(ledger)==load(OUT/"protocol_summary.json")["page_counts_sha256"]
    doc=json.loads(gzip.decompress(ledger.read_bytes()))
    tab,gold,pg=get_members(doc["references"])
    prior=originals(doc,tab,gold)
    data=dict(target=int_table(ADAPT/"support_counts.csv"), source=int_table(ZERO/"training/support.csv"),
              cells=repaired(tab,gold,pg,weights,prior))
    rr.recount(data,doc)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp=Path(tmpdir)
        (tmp/"packed").mkdir()
        files=["packed/"+f for f in ("blocks.csv","timing.json","correctness.json","repair.json")]
        for f in files:
            shutil.copyfile(DATA/f,tmp/f)
        shutil.copyfile(ledger,tmp/ledger.name)
        blob=json.dumps(data,separators=(",",":"),allow_nan=False).encode("utf-8")
        (tmp/"rest_counts.json.gz").write_bytes(gzip.compress(blob,mtime=0))
        files.append("rest_counts.json.gz")
        cfg=dict(study="Post-hoc label-recovery controls. Earlier experiments retained.",
            source=protocols["source"],target=protocols["target"],joint=protocols["joint"],source_missing_renders=1,
            caveats=["Only the original dual and shared 50-page development baselines covered all 375 pages.",
                     "Repaired refers to source alone at zero pages and support alone at 5 or 50. "
                     "Joint label recovery is reported separately for mixed5.",
                     "No new target training examples. Rest centers are estimated training labels.",
                     "The 407-page test includes the original ten. The protocol was developed on known panels."],
            inputs={f:sha(tmp/f) for f in [ledger.name,*files]},columns=list(rr.FIELDS),
            layout="Page ID, repaired fields in column order, then original reference_rest, predicted_rest, "
                   "matches_rest where available. Other baseline counts in page_counts.json.gz.",
            evaluation={"source":sha(ZERO/"evaluation/complete.json"),"target":sha(ADAPT/"complete.json"),
                        "joint":sha(JOINT/"complete.json")},
            totals=dict(source_pages=3256,target_pages=16422,source_scores=32,target_scores=147,
                        joint_pages=6256,joint_scores=56,prior_pages=sum(map(len,prior.values()))))
        (tmp/"rest_protocol.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        tables=rr.run(tmp,write=True)
        for f in [*files,"rest_protocol.json",*tables]:
            (OUT/f).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(tmp/f,OUT/f)
    rr.run(OUT)
    print("Rest label export complete",cfg["totals"])


if __name__=="__main__":
    export()
