"""Paired inference check for the optional, checkpoint-compatible sparse readout.

All comparisons are to the archived dual networks with the identical weights.
Nothing here trains, selects a checkpoint, changes an event or updates the
main evaluation. CUDA timing is separate to avoid cross-process contention.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
import statistics
import time
from xml.etree import ElementTree

import torch

from acl_cohorts import OL, load, save, sha
from eventnet_predict_dual import (DEST, as_xml, checkpoint, header_memory, load_net, run_net,
                                   setup, support_ids)
from run_eventnet_dual import SEED
from summarize_eventnet_dual import write, rows

OUT = DEST / "packed"
CASES = [(0,False,4),(5,True,1),(5,False,1),(50,False,4)]


def frozen(pages, target_only, views):
    if pages == 5 and not target_only:
        return DEST / "replay/predictions/main/dual/mixed5/5.json"
    setting = {0:"vsm4", 5:"vsm", 50:"hvsm4"}[pages]
    stage = {0:"source", 5:"shot5", 50:"full"}[pages]
    return DEST/"eval/dual"/stage/(setting+"_main.json")


def equivalent(a, b):
    assert a.keys() == b.keys()
    exact, sizes, altered, delta = 0, 0, 0, 0.
    for ident, events in a.items():
        others = b[ident]
        if len(others) != len(events):
            sizes += 1
        exact += int(others == events)
        altered += abs(len(others)-len(events))
        for first, second in zip(events, others):
            altered += int(first[1:] != second[1:])
            delta = max(delta, abs(first[0]-second[0]))
    return dict(identical=exact, sizes_changed=sizes, event_differences=altered, max_conf_delta=delta)


def metadata():
    names = ("eventnet_packed", "eventnet_predict_dual", "eventnet_dual", "staff_query_model",
             "verify_eventnet_packed")
    return dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                precision=torch.get_float32_matmul_precision(), cuda=torch.version.cuda,
                code={n:sha(Path(__file__).with_name(n+".py")) for n in names})


@torch.inference_mode()
def verify():
    dest = OUT/"correctness.json"
    data = setup()
    ids = data.man["tests"][OL]
    assert len(ids) == 34 and len({data.rows[i]["page"] for i in ids}) == 10
    data.prepare(ids)
    results = []
    banks = {}
    for pages, target, views in CASES:
        ck, mode = checkpoint(pages, target)
        if pages not in banks:
            support = support_ids(data, pages)
            banks[pages] = header_memory(data, support, ids, pages == 50)
        audit = frozen(pages, target, views)
        original = {i:[e for e in events if e[0] >= .25] for i,events in load(audit).items()}
        ref, fast = [run_net(load_net(ck, packed), data, ids, banks[pages], views == 4)
                     for packed in (False, True)]
        count = sum(map(len,ref.values()))
        xml_equal = sum(ElementTree.tostring(as_xml(ref[i]).getroot()) ==
                        ElementTree.tostring(as_xml(fast[i]).getroot()) for i in ids)
        result = dict(pages=pages, mode=mode, views=views, inputs=len(ids), events=count,
                      checkpoint=sha(ck), previous=sha(audit), xml_equal=xml_equal,
                      vs_archived=equivalent(original, ref), packed_vs_reference=equivalent(ref, fast))
        print(mode, pages, views, count, xml_equal, result["packed_vs_reference"], flush=True)
        results.append(result)
    save(dest, dict(**metadata(), results=results))
    for row in results:
        for comparison in ("vs_archived", "packed_vs_reference"):
            test = row[comparison]
            assert test["event_differences"] == test["sizes_changed"] == 0, row
            assert test["max_conf_delta"] < 1e-5, row
        assert row["xml_equal"] == 34


@torch.inference_mode()
def timing():
    """Warm-up + one interleaved two-model measurement, with GPU synchronization."""
    if not (DEST/"five_views/complete.json").exists():
        raise RuntimeError("Run after the four-view evaluation has finished.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = metadata()
    warmup, n, blocks = 30, 10, 20
    output = OUT/"timing.json"
    if output.exists():
        spec = load(output)
        assert all(spec[k] == v for k,v in cfg.items()) and spec["blocks_sha256"] == sha(OUT/"blocks.csv")
        print("Existing measurement", spec["results"])
        return
    results, trace = [], []
    path, _ = checkpoint(5)
    models = [load_net(path, accelerated) for accelerated in (False, True)]
    torch.manual_seed(SEED)
    for b in (1, 16):
        x = torch.rand(b,1,128,256,device="cuda")
        h = torch.rand(b,8,384,device="cuda")
        ids = torch.tensor([[j,16,4*t] for j in range(b) for t in range(16)],device="cuda")

        def forward(net):
            heat,_,grid,detail = net(x,h,True,native=x)
            attrs,_ = net.event_attributes(grid,ids,detail)
            return heat,attrs

        torch.testing.assert_close(forward(models[0]), forward(models[1]), atol=1e-5, rtol=1e-5)
        for net in models:
            for _ in range(warmup):
                forward(net)
        torch.cuda.synchronize()
        for block in range(blocks):
            for position in range(2):
                k = (position+block)%2
                t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0.record()
                for _ in range(n):
                    forward(models[k])
                t1.record()
                t1.synchronize()
                trace.append(dict(batch=b, block=block, position=position, packed=k, ms=t0.elapsed_time(t1)/n))
        ms = [statistics.median(r["ms"] for r in trace if r["batch"]==b and r["packed"]==k)
              for k in (0,1)]
        results.append(dict(batch=b, reference_ms=ms[0], packed_ms=ms[1], percent_saved=100*(1-ms[1]/ms[0])))
    print(results, flush=True)
    write(OUT/"blocks.csv",trace)
    save(output, dict(**cfg, checkpoint=sha(path), warmup=warmup, runs=n, blocks=blocks,
                      candidates_per_tile=16, tiles=[1,128,256], results=results,
                      blocks_sha256=sha(OUT/"blocks.csv")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timing", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Use assertions")
    if args.timing:
        timing()
    else:
        verify()
