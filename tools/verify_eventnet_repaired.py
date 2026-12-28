"""Verify cached main-panel reuse and optional packed inference on repaired fits."""
from pathlib import Path
from xml.etree import ElementTree as ET

import torch

from acl_cohorts import OL, load, save, sha
from eventnet_predict_dual import DEST, as_xml, run_net, setup, support_ids, load_net, header_memory
from eventnet_predict_repaired import checkpoint
from verify_eventnet_packed import equivalent, metadata

CASES=(
    ("source",0,4,"source_rests/evaluation","source","vsm4"),
    ("target5",5,1,"rest_repair","target5","vsm"),
    ("mixed5",5,4,"rest_repair","mixed5","vsm4"),
    ("target50",50,4,"rest_repair","target50","hvsm4"),
    ("joint5",5,4,"joint_rests","mixed5","vsm4"),
)


@torch.inference_mode()
def run():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    info=metadata()
    info["code"].update({name:sha(Path(__file__).with_name(name+".py"))
                         for name in ("eventnet_predict_repaired","verify_eventnet_repaired")})
    data=setup()
    ids=data.man["tests"][OL]
    assert len(ids)==34 and len({data.rows[i]["page"] for i in ids})==10
    data.prepare(ids)
    banks={}
    tests=[]
    for recipe,pages,views,group,training,kind in CASES:
        ck,_=checkpoint(recipe,"dual")
        if pages not in banks:
            banks[pages]=header_memory(data,support_ids(data,pages),ids,pages==50)
        path=DEST/group/"predictions/main"/training/"dual"/(kind+".json")
        if not path.exists() or not path.with_name("read.json").exists():
            raise RuntimeError(f"Awaiting main panel for {recipe}")
        read=load(path.with_name("read.json"))
        assert read["checkpoint"]==sha(ck) and read["reads"][kind]["sha"]==sha(path)
        prev=load(path)
        ref,fast=[run_net(load_net(ck,packed),data,ids,banks[pages],views==4) for packed in (False,True)]
        xml=sum(ET.tostring(as_xml(ref[i]).getroot())==ET.tostring(as_xml(fast[i]).getroot()) for i in ids)
        record=dict(recipe=recipe,pages=pages,views=views,inputs=len(ids),events=sum(map(len,ref.values())),
                    checkpoint=sha(ck),previous=sha(path),xml_equal=xml,
                    vs_archived=equivalent(prev,ref),packed_vs_reference=equivalent(ref,fast))
        tests.append(record)
        print(recipe,record["events"],xml,record["vs_archived"],record["packed_vs_reference"],flush=True)
    save(DEST/"packed/repair.json",dict(**info,results=tests))
    for r in tests:
        assert r["xml_equal"]==34
        for k in ("vs_archived","packed_vs_reference"):
            res=r[k]
            assert res["event_differences"]==res["sizes_changed"]==0 and res["max_conf_delta"]<1e-5,r


if __name__=="__main__":
    run()
