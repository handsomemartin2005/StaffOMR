"""Read all five-page models at identical archived RT-DETR-L proposals.

No reference coordinates enter decoding. All proposals surviving the archived
source-validation threshold participate in attention, including false positives.
"""
from pathlib import Path
import cv2
import numpy as np
import torch
from acl_cohorts import OL, ROOT, load, save, sha
from acl_ol_memory import Context
from run_eventnet_dual import configure
from eventnet_dual_control import build as regular
from staff_query_model import DIM, WIDTH, attrs_to_event
import divisi_same_encoder as hom
from divisi_same_encoder import ref, rp, SEED, JOINT, index, rows
from eval_divisi_same_encoder import panels

DETECTOR=ref.DEST/"center_swaps/rtdetr"/OL
OUT=ref.DEST/"binding"
ARMS=("grammar","grammar_modern","shared","late_mean","swap",*hom.ARMS,"dual")


def weights(arm):
    base=hom.OUT if arm in hom.ARMS else ref.OUT if arm in ref.ARMS else JOINT
    path=base/"models/mixed5"/arm/"selected.pt"
    record=index(rows(base/"training.csv"),"arm")[arm,]
    assert sha(path)==record["checkpoint"]
    spec=load(hom.OUT/"protocol.json")
    assert record["labels"]==spec["mixed_labels"] and record["stream"]==spec["mixed_stream"]
    return path


def network(arm,path):
    builder=hom.build if arm in hom.ARMS else ref.build if arm in ref.ARMS else regular
    model=builder(arm,SEED)
    obj=torch.load(path,map_location="cpu",weights_only=True)
    assert obj["step"]==120 and obj["threshold"]==.25
    model.load_state_dict(obj["model"],strict=True)
    return model.eval()


def coordinates(panel,ids,five):
    base=DETECTOR/"5"
    meta=load(base/(panel+".json"))
    path=base/(panel+"_events.json")
    assert meta["predictions"]==sha(path) and meta["bank"]==five
    assert meta["checkpoint"]==sha(base/"selected.pt")
    assert meta["threshold"]==load(DETECTOR/"0/threshold.json")["threshold"]==.35
    raw=load(path)
    assert set(ids)==set(raw)
    points={i:[(j,x,y) for conf,_,_,j,x,y,_ in raw[i] if conf>=.35] for i in ids}
    for i,pts in points.items():
        assert len(pts)==len(set(pts))==len(raw[i])
        assert all(x%4==y%4==0 for _,x,y in pts)
    return points


def blocks(data,ids,bank,points):
    # Keep each tile intact. No attention runs across tile boundaries.
    assert WIDTH==256
    tiles,headers,indices,keys,priors=[],[],[],[],[]
    for i in ids:
        for (_,j,im,_),h in data.cache[i]:
            padded=np.pad(im,((0,0),(32,WIDTH)))
            for start in range(0,im.shape[1],192):
                coords=[(x,y) for staff,x,y in points[i] if staff==j and start<=x<start+192]
                if not coords:
                    continue
                for x,y in coords:
                    assert 0<=x<im.shape[1] and 0<=y<128
                    indices.append((len(tiles),y//4,(x-start)//4+8))
                    keys.append((i,j,x,y))
                    priors.append(bank[i,j])
                tiles.append(padded[:,start:start+WIDTH])
                headers.append(h)
                if len(tiles)==48:
                    yield tiles,headers,indices,keys,priors
                    tiles,headers,indices,keys,priors=[],[],[],[],[]
    if tiles:
        yield tiles,headers,indices,keys,priors


@torch.inference_mode()
def decode(model,blocks,points):
    context=Context(model)
    result={i:[] for i in points}
    for tiles,headers,indices,keys,priors in blocks:
        inp=torch.as_tensor(np.stack(tiles),device="cuda")[:,None].float()/255
        context.c,context.k=(torch.stack(x) for x in zip(*priors))
        idx=torch.tensor(indices,device="cuda")
        _,_,grid,detail=model(inp,torch.stack(headers),return_features=True,native=inp)
        vals,_=model.event_attributes(grid,idx,detail)
        attr=torch.stack([vals[key].argmax(-1) for key in DIM],1)
        joint=vals["pitch"].flatten(1).argmax(-1)
        attr[:,4],attr[:,5]=joint%5,joint//5
        for (i,j,x,y),row in zip(keys,attr.cpu().tolist(),strict=True):
            pitch,duration=attrs_to_event(row,y)
            result[i].append([j,x,y,pitch,str(duration)])
    for i,ev in result.items():
        assert [tuple(e[:3]) for e in ev]==points[i]
    return result


def main():
    assert __debug__
    configure()
    cv2.setNumThreads(1)
    data=rp.Data()
    files={arm:weights(arm) for arm in ARMS}
    config=dict(driver=sha(Path(__file__)),panels=sha(ROOT/"tools/eval_divisi_same_encoder.py"),
                weights={a:sha(path) for a,path in files.items()},manifest=data.man["frozen"],
                centers="RT-DETR-L five-page single-view, source-validation threshold 0.35",
                threshold=0.35, support_pages=5, attention="all retained candidates per tile")
    lock=OUT/"protocol.json"
    if not lock.exists():
        save(lock,config)
    assert load(lock)==config
    for panel,tab,ids,pools in panels(data):
        points=coordinates(panel,ids,pools[5])
        bank=rp.header_memory(data,pools[5],ids,False)
        batches=list(blocks(data,ids,bank,points))
        save(OUT/panel/"points.json",points)
        for arm,path in files.items():
            dest=OUT/panel/(arm+".json")
            record=OUT/panel/(arm+"_meta.json")
            if not record.exists():
                pred=decode(network(arm,path),batches,points)
                save(dest,pred)
                save(record,dict(protocol=sha(lock),coords=sha(OUT/panel/"points.json"),
                                 predictions=sha(dest),n=sum(map(len,pred.values()))))
            meta=load(record)
            assert meta["protocol"]==sha(lock) and meta["predictions"]==sha(dest)
            assert meta["coords"]==sha(OUT/panel/"points.json")
            print(panel,arm,meta["n"],flush=True)
        del batches


if __name__=="__main__":
    main()
