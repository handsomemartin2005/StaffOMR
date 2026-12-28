"""Run a checked rest-repair experiment on one printed staff-system image.

No existing model, cached label, or output is modified. The default uses
source-only VSM4. Supply --pages 5 or --pages 50 for the separate support
label repair models. --packed is available only for the dual network.
"""
import argparse
from pathlib import Path

import torch

from acl_cohorts import load,sha
from eventnet_predict_dual import (DEST,SEED,setup,support_ids,add_input,run_net,
                                   header_memory,write_results,load_net)
from eventnet_replay_controls import model
from summarize_eventnet_dual import rows,index


def config(pages,arm,views,target_only=False,rhythm=False,packed=False,joint=False):
    if pages not in (0,5,50) or views not in (1,4) or arm not in ("grammar","grammar_modern","shared","dual","swap"):
        raise ValueError("Unknown experiment")
    if packed and arm!="dual":
        raise ValueError("The packed readout requires dual")
    if rhythm and (pages!=50 or views!=4):
        raise ValueError("RhythmContext requires 50 pages and four views")
    if target_only and pages!=5:
        raise ValueError("--target-only is the 5-page training control")
    if pages==50 and views!=4:
        raise ValueError("Use HVSM4 for the repaired 50-page endpoint")
    if target_only and (views!=1 or arm=="grammar_modern"):
        raise ValueError("5-page target-only controls use one view, with grammar, shared or dual")
    if arm=="swap" and (pages!=5 or target_only):
        raise ValueError("Swap was evaluated for 5-page source replay only")
    if joint:
        if pages!=5 or target_only or arm=="swap":
            raise ValueError("Joint repair was evaluated for 5-page replay with grammar, grammar_modern, shared and dual")
        return "joint5"
    if pages:
        return "target50" if pages==50 else ("target5" if target_only else "mixed5")
    return "source"


def checkpoint(recipe,arm):
    source=recipe=="source"
    base=DEST/{"source":"source_rests/training","joint5":"joint_rests"}.get(recipe,"rest_repair")
    protocol=base/("protocol.json" if source else "training_protocol.json")
    marker=load(base/"trained.json")
    if marker["protocol"]!=sha(protocol) or marker["training"]!=sha(base/"training.csv"):
        raise ValueError("Training manifest changed")
    cfg=load(protocol)
    if cfg["seed"]!=SEED:
        raise ValueError("Unknown fit")
    if source:
        row=index(rows(base/"training.csv",4),"arm")[arm,]
        folder=base/"OLiMPiC"/f"{SEED}_480"/arm/"source"
    elif recipe=="joint5":
        row=index(rows(base/"training.csv",4),"arm")[arm,]
        folder=base/"models/mixed5"/arm
    else:
        row=index(rows(base/"training.csv",12),"recipe","arm")[recipe,arm]
        folder=base/"models"/recipe/arm
    path=folder/"selected.pt"
    if sha(path)!=row["checkpoint"] or float(row["threshold"])!=.25:
        raise ValueError("Checkpoint or threshold changed")
    return path,row["original"]


@torch.inference_mode()
def predict(image,*,pages=0,views=4,arm="dual",target_only=False,rhythm=False,packed=False,joint=False):
    recipe=config(pages,arm,views,target_only,rhythm,packed,joint)
    path,prior=checkpoint(recipe,arm)
    data=setup()
    i=add_input(data,image)
    ids=support_ids(data,pages)
    bank=header_memory(data,ids,[i],pages==50)
    widths={i:[im.shape[1] for (_,_,im,_),_ in data.cache[i]]}
    if arm=="dual":
        net=load_net(path,packed)
    else:
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["threshold"]!=.25:
            raise ValueError("Unregistered threshold")
        net=model(arm,SEED)
        net.load_state_dict(state["model"],strict=True)
    notes=run_net(net.eval(),data,[i],bank,views==4)
    edits=0
    if rhythm:
        from apply_eventnet_context import correct
        notes,trace=correct(notes,widths)
        edits=len(trace["edits"])
    return dict(image_sha256=sha(image),checkpoint_sha256=sha(path),original_checkpoint_sha256=prior,
                pages=pages,mode={"mixed5":"source_replay","joint5":"source_replay","source":"source"}.get(recipe,"target_only"),
                arm=arm,rest_repair="joint" if joint else ("support" if pages else "source"),recipe=recipe,
                views=views,threshold=.25,packed=packed,rhythm=rhythm,edits=edits,
                coordinates="0-based staff, normalized pixels, center line y=64, spacing=8",
                duration_unit="quarter",layout=["confidence","pitch","duration","staff","x","y","attributes"],
                widths=widths,events=notes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("--out",type=Path,required=True,help="New folder for events.json and events.musicxml")
    p.add_argument("--arm",default="dual",choices=["grammar","grammar_modern","shared","dual","swap"])
    p.add_argument("--pages",default=0,type=int,choices=[0,5,50])
    p.add_argument("--views",default=4,type=int,choices=[1,4])
    p.add_argument("--target-only",action="store_true")
    p.add_argument("--joint",action="store_true",help="Repair both source and 5-page replay labels")
    p.add_argument("--rhythm",action="store_true")
    p.add_argument("--packed",action="store_true")
    args=vars(p.parse_args())
    out=args.pop("out")
    if out.exists():
        p.error("Use a new output directory")
    try:
        result=predict(**args)
    except ValueError as ex:
        p.error(str(ex))
    write_results(result,out)


if __name__=="__main__":
    main()
