"""A single inference timing session on synthetic EventNet tiles.

Times forward and the sparse readout for a fixed set of preselected notes,
not loading, header encoding, retrieval, candidate search, shifting or XML.
"""
import platform
from pathlib import Path
import statistics

import torch

from acl_cohorts import ROOT, sha, load, save
from eventnet_dual_control import build
from run_eventnet_dual import SEED, DEST, stage
from summarize_eventnet_dual import ARMS, rows, index, write

OUT=DEST/"timing"
BATCHES=(1,16)
WARMUP=30
BLOCKS=20
FORWARDS=10


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    assert all((DEST/n/"complete.json").exists() for n in ("replay","source_budget"))
    metadata=index(rows(DEST/"matched/training.csv",35),"arm","shots","steps")
    env=dict(driver=sha(Path(__file__)),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
             cuda=torch.version.cuda,python=platform.python_version(),precision=torch.get_float32_matmul_precision(),
             seed=SEED,warmup=WARMUP,batches=list(BATCHES),blocks=BLOCKS,forwards=FORWARDS,candidates_per_tile=16,
             crops=[1,128,256],headers=[8,384],source=sha(DEST/"matched/training.csv"),
             measured="CUDA events per forward including native and event_attributes, preselected indices, FP32",
             excluded="data, preprocessing, DINOv2, retrieval, candidate search, consensus, decode, export")
    path=OUT/"protocol.json"
    if path.exists():
        assert load(path)==env
    else:
        save(path,env)
    if (OUT/"complete.json").exists():
        assert load(OUT/"complete.json")["protocol"]==sha(path)
        print("Existing single timing session retained.")
        return
    models={}
    for arm in ARMS:
        src=stage(arm,0)/"selected.pt"
        assert sha(src)==metadata[arm,"0","0"]["checkpoint"]
        net=build(arm,SEED)
        ck=torch.load(src,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        models[arm]=net.eval()
    torch.manual_seed(SEED)
    totals,blocks=[],[]
    for b in BATCHES:
        x=torch.rand(b,1,128,256,device="cuda")
        h=torch.rand(b,8,384,device="cuda")
        idx=torch.tensor([[j,16,4*t] for j in range(b) for t in range(16)],device="cuda")
        def apply(net):
            heat,_,grid,aux=net(x,h,True,native=x)
            return heat,net.event_attributes(grid,idx,aux)[0]
        for net in models.values():
            for _ in range(WARMUP):
                heat,attrs=apply(net)
            assert heat.shape==(b,32,64) and heat.isfinite().all()
            assert all(v.shape[0]==16*b and v.isfinite().all() for v in attrs.values())
        torch.cuda.synchronize()
        for i in range(BLOCKS):
            for j in range(len(ARMS)):
                arm=ARMS[(i+j)%len(ARMS)]
                net=models[arm]
                a,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(FORWARDS):
                    apply(net)
                z.record()
                z.synchronize()
                blocks.append(dict(batch=b,arm=arm,block=i,position=j,ms=a.elapsed_time(z)/FORWARDS))
        for arm in ARMS:
            values=[v["ms"] for v in blocks if v["batch"]==b and v["arm"]==arm]
            latency=statistics.median(values)
            r=dict(batch=b,arm=arm,median_ms=latency,ms_per_tile=latency/b,tiles_per_s=1000*b/latency)
            totals.append(r)
            print(b,arm,round(latency,3),"ms / batch",round(1000*b/latency,2),"tiles/s",flush=True)
    write(OUT/"blocks.csv",blocks)
    write(OUT/"summary.csv",totals)
    save(OUT/"complete.json",dict(protocol=sha(path),blocks=sha(OUT/"blocks.csv"),summary=sha(OUT/"summary.csv")))


if __name__=="__main__":
    main()
