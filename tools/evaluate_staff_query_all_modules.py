"""Evaluate baseline, phase FiLM, and the all-module model on frozen OLiMPiC pages."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from rebuttal_metrics import musicxml_element_events, xml_root
from staff_query_data import CORPUS, OUT, ROOT, save, split
from staff_query_model import EventNet, Headers, predict_strip, records
from staff_query_unified import ALL_MODULES


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(path, options):
    saved=torch.load(path,map_location="cuda",weights_only=True)
    model=EventNet(**options).cuda().eval()
    model.load_state_dict(saved["model"])
    return model,float(saved["threshold"]),saved


def main(destination,events_phase_checkpoint=None):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest_path=ROOT/"outputs/ten_per_dataset/manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    pages=[page for page in manifest["pages"] if page["dataset"]=="OLiMPiC"]
    assert len(pages)==10
    development=split()
    excluded={item.split("/")[1] for key in ("train","validation") for item in development[key]}
    page_samples={}
    samples=[]
    for page in pages:
        current=[]
        for item in page["items"]:
            image=ROOT/item["image"];reference=ROOT/item["reference"]
            assert sha256(image)==item["image_sha256"]
            assert sha256(reference)==item["reference_sha256"]
            relative=Path(item["image"]).relative_to(".local-tools/olimpic-1.0-synthetic")
            sample=relative.with_suffix("").as_posix()
            assert sample.split("/")[1] not in excluded
            current.append(sample);samples.append(sample)
        page_samples[page["page"]]=current
    entries=records(samples)
    headers=Headers()
    memories=[];styles=[]
    for start in range(0,len(entries),32):
        memory,style=headers.encode([entry[2] for entry in entries[start:start+32]])
        memories.append(memory);styles.append(style)
    memories=torch.cat(memories);styles=torch.cat(styles)
    del headers

    options={
        "baseline":dict(),
        "phase_film":dict(phase_film=True),
        "lattice":dict(phase_film=True,anisotropic=True),
        "causal":dict(causal_scan=True),
        "events":dict(sparse_events=True,pitch_grammar=True),
        "events_phase":dict(phase_film=True,sparse_events=True,pitch_grammar=True),
        "style":dict(style_film=True),
        "all_modules":ALL_MODULES,
    }
    models={}
    checkpoints={}
    for name,model_options in options.items():
        path=OUT/("best.pt" if name=="baseline" else name+"/best.pt")
        if name=="events_phase" and events_phase_checkpoint is not None:
            path=events_phase_checkpoint
        models[name],threshold,saved=load_checkpoint(path,model_options)
        checkpoints[name]=(path,threshold,saved)

    metrics=("joint","pitch","duration")
    gold={}
    for sample in samples:
        events=musicxml_element_events(xml_root(CORPUS/(sample+".musicxml")),implicit_rest=False)
        gold[sample]={"joint":Counter((e.pitch,e.duration) for e in events),
                      "pitch":Counter(e.pitch for e in events),
                      "duration":Counter(e.duration for e in events)}
    predictions={name:{sample:{metric:Counter() for metric in metrics} for sample in samples}
                 for name in models}
    for name,model in models.items():
        threshold=checkpoints[name][1]
        for index,(sample,_,image,_) in enumerate(entries):
            kwargs={}
            if name in ("style","all_modules"):
                kwargs.update(style=styles[index:index+1],native_image=image)
            for confidence,pitch,duration,*_ in predict_strip(model,image,memories[index:index+1],**kwargs):
                if confidence<threshold:
                    continue
                predictions[name][sample]["joint"][(pitch,duration)]+=1
                predictions[name][sample]["pitch"][pitch]+=1
                predictions[name][sample]["duration"][duration]+=1

    report={"protocol":"outputs/ten_per_dataset/manifest.json, OLiMPiC, 10 source-page units",
            "manifest_sha256":sha256(manifest_path),"checkpoints":{},"pages":[]}
    for name,(path,threshold,saved) in checkpoints.items():
        report["checkpoints"][name]={"sha256":sha256(path),"threshold":threshold,
                                     "dev_f1":float(saved["dev_f1"]),"step":int(saved["step"]),
                                     "parameters":sum(p.numel() for p in models[name].parameters())}
    totals={name:{metric:Counter() for metric in metrics} for name in models}
    for page in pages:
        row={"page":page["page"],"unit":page["unit"],"lineages":len(page["items"]),"models":{}}
        for name in models:
            row["models"][name]={}
            for metric in metrics:
                page_gold=sum((gold[sample][metric] for sample in page_samples[page["page"]]),Counter())
                page_pred=sum((predictions[name][sample][metric] for sample in page_samples[page["page"]]),Counter())
                matches=(page_gold&page_pred).total()
                values={"gold":page_gold.total(),"predicted":page_pred.total(),"matches":matches}
                totals[name][metric].update(values)
                row["models"][name][metric]={**values,"f1":200*matches/max(1,values["gold"]+values["predicted"])}
        report["pages"].append(row)
    report["summary"]={}
    for name,metric_rows in totals.items():
        report["summary"][name]={}
        for metric,values in metric_rows.items():
            report["summary"][name][metric]={**values,"f1":200*values["matches"]/max(1,values["gold"]+values["predicted"])}
    deltas=np.asarray([row["models"]["all_modules"]["joint"]["f1"]-row["models"]["phase_film"]["joint"]["f1"] for row in report["pages"]])
    report["all_vs_phase"]={"page_deltas":deltas.tolist(),"wins":int((deltas>0).sum()),"mean":float(deltas.mean()),"median":float(np.median(deltas))}
    save(destination,report)
    for name,metric_rows in report["summary"].items():
        print(name,{metric:round(row["f1"],2) for metric,row in metric_rows.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT/"all_modules/fixed_olimpic_10_report.json")
    parser.add_argument("--events-phase-checkpoint",type=Path)
    arguments=parser.parse_args()
    main(arguments.output,arguments.events_phase_checkpoint)
