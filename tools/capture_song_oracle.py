"""Capture the frozen model's accepted candidates and its image coordinate transforms."""
import csv
import json
import cv2
import torch
from evaluate_local_song_pairs import DEST
from evaluate_lieder_pairs import freeze, digest
from staff_header_reader import HeaderReader
from staff_query_evaluate import Transcriber
from staff_query_data import strips

if __name__ == "__main__":
    freeze(DEST)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    model = HeaderReader(Transcriber())
    with (DEST/"manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    pages = {}
    for rec in manifest:
        folder = DEST/rec["page"]
        assert digest(folder/"reference.musicxml") == rec["reference_sha256"]
        for view in ("pdf", "rendered"):
            path = folder/(view+".png")
            assert digest(path) == rec[view+"_sha256"]
            events, headers = model.image(path)
            geom = strips(path, True, False, True)
            assert len(geom) == len(headers) == 2*int(rec["systems"])
            pages[folder.name+"/"+view] = dict(
                events=[e for e in events["C"] if e["kept"]],
                keys=[h["C"] for h in headers],
                transforms=[[float(x) for x in g[:3]] for _,g in geom])
    dest = DEST/"position_oracle"
    dest.mkdir(exist_ok=True)
    (dest/"accepted.json").write_text(json.dumps(pages))
