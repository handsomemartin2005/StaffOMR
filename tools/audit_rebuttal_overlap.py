from __future__ import annotations

import hashlib
import re
from collections import defaultdict
import numpy as np
from PIL import Image
from rebuttal_common import OUT, ROOT, manifest, read_json, relative, sha256, write_csv, write_json


def fingerprint(path):
    with Image.open(path) as source:
        im=source.convert("RGB")
        pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        small=np.array(im.convert("L").resize((17,16),Image.Resampling.LANCZOS))
        bits=(small[:,1:]>small[:,:-1]).flatten()
        value=int.from_bytes(np.packbits(bits).tobytes(),"big")
        return {"sha256":sha256(path),"pixel_sha256":pixel,"dhash256":f"{value:064x}","width":im.width,"height":im.height}


def main():
    rows=[]
    for split in ("train","val"):
        images=read_json(ROOT/f"outputs/v2_deim_ds_all_expanded_clean/annotations/instances_{split}.json")["images"]
        for image in images:
            path=ROOT/"ds2_dense/ds2_dense/images"/image["file_name"]
            score=re.match(r"lg-(\d+)",path.name)
            rows.append({"split":split,"path":relative(path),"source_score_id":score[1] if score else "",**fingerprint(path)})
            if len(rows)%100==0:
                print(f"Fingerprint source images {len(rows)}/1714",flush=True)
    write_json(OUT/"A1/detector_source_fingerprints.json",rows)
    targets=[{**i,**fingerprint(ROOT/i["image"])} for i in manifest()]
    exact=[]
    near=[]
    for item in targets:
        distance=[]
        for source in rows:
            if item["sha256"]==source["sha256"] or item["pixel_sha256"]==source["pixel_sha256"]:
                exact.append({"item_id":item["item_id"],"source_path":source["path"],"source_split":source["split"],"file_exact":item["sha256"]==source["sha256"],"pixel_exact":item["pixel_sha256"]==source["pixel_sha256"]})
            distance.append(((int(item["dhash256"],16)^int(source["dhash256"],16)).bit_count(),source))
        for gap,source in sorted(distance,key=lambda x:x[0])[:3]:
            near.append({"item_id":item["item_id"],"source_path":source["path"],"source_split":source["split"],"dhash256_hamming":gap,"flagged_at_12":gap<=12})
    source_ids={r["source_score_id"] for r in rows if r["source_score_id"]}
    target_ids={i["document_id"] for i in manifest() if i["dataset"]=="olimpic"}
    split_ids={split:{r["source_score_id"] for r in rows if r["split"]==split and r["source_score_id"]} for split in ("train","val")}
    write_csv(OUT/"A1/overlap_exact_matches.csv",exact)
    write_csv(OUT/"A1/overlap_nearest_candidates.csv",near)
    write_json(OUT/"A1/overlap_audit.json",{"scope":"Locally available DeepScores detector training and validation images versus locked Polish/Debussy/OLiMPiC inputs","source_images":len(rows),"target_images":len(targets),"exact_matches":exact,"near_duplicate_method":"256-bit horizontal difference hash after 17x16 luminance resize; <=12 flagged for inspection, three nearest per target retained; coarse screen, not crop-invariant or score-identity proof","near_candidates_flagged":sum(r["flagged_at_12"] for r in near),"olimpic_source_score_id_intersection":sorted(source_ids&target_ids),"source_train_val_score_overlap_count":len(split_ids["train"]&split_ids["val"]),"unknown_scope":["SAM2 pretraining corpus","third-party baseline pretraining overlap beyond accessible manifests","equivalent musical content under different identifiers","crops and transformed renderings not detected by this coarse whole-image hash"]})
    print("Overlap audit complete",len(exact),"exact matches",sum(r["flagged_at_12"] for r in near),"near candidates",flush=True)


if __name__=="__main__":
    main()
