"""Score ten locked images, preserve every decoded score and measure decoder cost."""
import csv
import json
import statistics
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch

from score_cycle_data import OUT, ROOT, SEED, manifest, save
from score_cycle_features import DURS, LETTERS, inputs
from score_cycle_model import Decoder, VARIANTS, augment, batch, files
from rebuttal_metrics import edit_counts, measure_onset_tokens, musicxml_element_events, multiset_counts, xml_root


def decoded(out, item, threshold):
    probability = out["exists"][0].softmax(-1)[:,1].cpu().numpy()
    idx = np.flatnonzero(probability>=threshold)
    labels = {k:out[k][0].argmax(-1).cpu().numpy() for k in ("pitch","alter","dur","bar","onset","voice","stem","beam")}
    result = []
    for i in idx:
        event = {k:int(v[i]) for k,v in labels.items()}
        event.update(anchor=int(i), probability=float(probability[i]), x=float(item["xy"][i,0]),
                     y=float(item["xy"][i,1]), staff=1+max(0,round(float(item["features"][i,2])*3)))
        result.append(event)
    return result


def musicxml(events):
    def child(parent,key,value):
        ET.SubElement(parent,key).text = str(value)
    root = ET.Element("score-partwise",version="4.0")
    part_list = ET.SubElement(root,"part-list")
    child(ET.SubElement(part_list,"score-part",id="P1"),"part-name","Piano")
    part = ET.SubElement(root,"part",id="P1")
    for bar in range(1+max((e["bar"] for e in events),default=0)):
        measure = ET.SubElement(part,"measure",number=str(bar+1))
        if bar==0:
            attrs = ET.SubElement(measure,"attributes")
            child(attrs,"divisions",48)
            child(attrs,"staves",max((e["staff"] for e in events),default=1))
        cursor = 0
        for e in sorted((e for e in events if e["bar"]==bar),key=lambda e:(e["onset"],e["voice"],e["x"])):
            onset = 4*e["onset"]
            if onset!=cursor:
                child(ET.SubElement(measure,"forward" if onset>cursor else "backup"),"duration",abs(onset-cursor))
            note = ET.SubElement(measure,"note")
            if e["dur"]==0:
                ET.SubElement(note,"grace")
            if e["pitch"]==63:
                ET.SubElement(note,"rest")
            else:
                p = ET.SubElement(note,"pitch")
                child(p,"step",LETTERS[e["pitch"]%7])
                if e["alter"]!=2:
                    child(p,"alter",e["alter"]-2)
                child(p,"octave",e["pitch"]//7)
            units = int(48*DURS[e["dur"]])
            if units:
                child(note,"duration",units)
            child(note,"voice",1+e["voice"])
            if e["stem"] and e["pitch"]!=63:
                child(note,"stem",("none","up","down")[e["stem"]])
            child(note,"staff",e["staff"])
            cursor = onset+units
    return root


def score(root,gold):
    p = musicxml_element_events(root,implicit_rest=False)
    g = musicxml_element_events(gold,implicit_rest=False)
    matches = {kind: multiset_counts(g,p,kind)["matches"] for kind in ("joint","pitch","duration")}
    structure = edit_counts(measure_onset_tokens(gold),measure_onset_tokens(root))
    return dict(**matches,predicted=len(p),gold=len(g),absolute_count_error=abs(len(g)-len(p)),
                edits=structure["edit_cost"],tokens=structure["gold_tokens"])


def aggregate(rows):
    sums = Counter()
    for row in rows:
        sums.update({k:row[k] for k in ("gold","predicted","joint","pitch","duration","edits","tokens","absolute_count_error")})
    return dict(n=len(rows),matches=sums["joint"],gold=sums["gold"],predicted=sums["predicted"],
                **{k+"_f1":200*sums[k]/max(1,sums["predicted"]+sums["gold"]) for k in ("joint","pitch","duration")},
                count_mae=sums["absolute_count_error"]/len(rows),structure_error=100*sums["edits"]/sums["tokens"])


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        table = csv.DictWriter(stream,fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def compare_sets(before,after,gold):
    def counts(root):
        return Counter(musicxml_element_events(root,implicit_rest=False))
    original,updated,ref = map(counts,(before,after,gold))
    old,new = original&ref,updated&ref
    return dict(recovered=sum((new-old).values()),lost=sum((old-new).values()),
                added=sum((updated-original).values()),removed=sum((original-updated).values()))


@torch.inference_mode()
def run(matched_detector=False):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    test = manifest()["test"]
    destination = OUT/"matched_detector" if matched_detector else OUT
    destination.mkdir(parents=True,exist_ok=True)
    data = []
    if not matched_detector:
        data = files(test)
    results,diagnostics,latencies = [],[],[]
    chosen = {}
    # Report real feature extraction latency from the frozen visual evidence.
    for row in test:
        start = time.perf_counter()
        source = {k:v for k,v in row.items() if k!="shapes"} if matched_detector else row
        live = inputs(source)
        elapsed = time.perf_counter()-start
        if matched_detector:
            data.append({k:torch.from_numpy(v) for k,v in live.items()})
        else:
            with np.load(OUT/"features"/(row["name"]+".npz")) as saved:
                assert all(np.array_equal(live[k],saved[k]) for k in live)
        latencies.append(dict(name=row["name"],stage="image_and_frozen_symbols_to_patches",ms=elapsed*1000))
    for variant in ["rigor","independent",*VARIANTS]:
        if variant!="rigor":
            checkpoint = torch.load(OUT/(variant+".pt"),weights_only=True,map_location="cuda")
            model = Decoder(checkpoint["features"],variant).cuda().eval()
            model.load_state_dict(checkpoint["model"])
            chosen[variant] = {k:checkpoint[k] for k in ("epoch","threshold","dev_f1")}
        for row,item in zip(test,data):
            folder = destination/"predictions"/variant
            folder.mkdir(exist_ok=True,parents=True)
            path = folder/(row["name"]+".musicxml")
            if variant=="rigor":
                path.write_bytes((ROOT/row["baseline"]).read_bytes())
            else:
                args = batch([item])
                pred,rendered,first = model(*args)
                events = decoded(pred,item,checkpoint["threshold"])
                save(path.with_suffix(".json"),events)
                ET.ElementTree(musicxml(events)).write(path,encoding="utf-8",xml_declaration=True)
                times = []
                for _ in range(5):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    repeated = model(*args)[0]
                    musicxml(decoded(repeated,item,checkpoint["threshold"]))
                    torch.cuda.synchronize()
                    times.append((time.perf_counter()-start)*1000)
                latencies.append(dict(name=row["name"],stage=variant+"_patches_to_xml_tree",ms=statistics.median(times)))
                if first is not None:
                    draft = musicxml(decoded(first,item,checkpoint["threshold"]))
                    ET.ElementTree(draft).write(folder/(row["name"]+".first.xml"),encoding="utf-8")
                    example = torch.cat([args[1][0,:16],rendered[0,:16],
                                         abs(args[1][0,:16]-rendered[0,:16])],1)
                    strip = example.permute(1,0,2).reshape(example.shape[1],-1).cpu().numpy()
                    cv2.imwrite(str(folder/(row["name"]+".png")),np.uint8(255*(1-strip.clip(0,1))))
                # Deterministic paired perturbation applied to the same ten images' candidate crops.
                torch.manual_seed(SEED+test.index(row))
                alt = model(args[0],augment(args[1]),*args[2:])[0]
                alt_xml = musicxml(decoded(alt,item,checkpoint["threshold"]))
            gold = xml_root(ROOT/row["reference"])
            prediction = xml_root(path)
            scores = score(prediction,gold)
            results.append(dict(name=row["name"],domain=row["domain"],variant=variant,**scores))
            if variant!="rigor":
                info = compare_sets(draft,prediction,gold) if first is not None else dict.fromkeys(
                            ("recovered","lost","added","removed"),0)
                diagnostics.append(dict(name=row["name"],domain=row["domain"],variant=variant,**info,
                                        **{"perturbed_"+k:v for k,v in score(alt_xml,gold).items()}))
    write_csv(destination/"per_image.csv",results)
    write_csv(destination/"refinement_and_stability.csv",diagnostics)
    write_csv(destination/"timings.csv",latencies)
    summary = []
    for domain in ["all","debussy","olimpic"]:
        for variant in ["rigor","independent",*VARIANTS]:
            rows = [r for r in results if r["variant"]==variant and (domain=="all" or r["domain"]==domain)]
            summary.append(dict(domain=domain,variant=variant,**aggregate(rows)))
    write_csv(destination/"summary.csv",summary)
    save(destination/"selected_checkpoints.json",chosen)
    print(json.dumps(summary[:5],indent=1))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--matched-detector",action="store_true")
    run(parser.parse_args().matched_detector)
