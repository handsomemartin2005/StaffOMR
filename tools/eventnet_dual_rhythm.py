"""A development-only check for plain versus triplet eighth notes.

Only the original 50 support pages supervise this model. The auxiliary
numeral objective uses horizontal intervals derived from MusicXML tuplet
endpoints, never annotated numeral boxes. No original weights are changed.
"""
import time
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acl_cohorts import D, OL, ROOT, load, save, sha, validate
from eventnet_dual_dev import DEV, MODELS, OUT, SEED, baseline
from staff_query_data import RATIOS, TYPES, derive, strips
from staff_query_model import attrs_to_event

WIDTH = 192
HALF = WIDTH // 2
STEPS = 900
BATCH = 48
EIGHTH = TYPES.index("eighth")
TRIPLET = [j for j, (a, b) in enumerate(RATIOS) if 3*b == 2*a]
UNCHANGED = (.25, .75)
MODEL = OUT / "rhythm.pt"
PROTOCOL = OUT / "rhythm_protocol.json"


def eligible(attributes):
    rest, typ, dots, ratio, _, _, grace = attributes
    return (not rest and typ == EIGHTH and dots == 0 and not grace
            and (ratio == 0 or ratio in TRIPLET))


def marks(notes, ids, labels):
    """Return x midpoints only when both endpoints and a printed 3 are present."""
    x = {i:float(y[0]) for i, y in zip(ids, labels, strict=True)}
    ongoing = {}
    midpoints = []
    for i in sorted(x):
        note = notes[i-1]
        for item in note.findall("notations/tuplet"):
            key = (note.findtext("voice", "1"), item.get("number", "1"))
            if item.get("type") == "start":
                ongoing.pop(key, None)
                if (item.get("show-number") != "none"
                        and note.findtext("time-modification/actual-notes") == "3"):
                    ongoing[key] = x[i]
            elif item.get("type") == "stop" and key in ongoing:
                left = ongoing.pop(key)
                if x[i] > left:
                    midpoints.append((left+x[i])*.5)
    return midpoints


def example(im, events, event):
    # A single staff with the selected note in the center. Two extra 1D
    # channels record the spacing of all events and of eighth notes.
    x, y, _ = event
    start = int(round(x)) - HALF
    pic = np.zeros((128, WIDTH), np.uint8)
    a, b = max(0, start), min(im.shape[1], start+WIDTH)
    pic[:, a-start:b-start] = im[:, a:b]
    spacing = np.zeros((2, WIDTH//4), np.float32)
    for u, v, att in events:
        col = int(round((u-start)/4))
        if 0 <= col < spacing.shape[-1]:
            spacing[0, col] = 1
            if att[1] == EIGHTH and not att[0] and not att[6]:
                spacing[1, col] = 1
    return pic, spacing, (y-64)/32


def training(support):
    m = load(D / "manifest.json")
    assert support == sum(m["supports"][OL][str(SEED)], []) and len(support) == 184
    assert len({m["rows"][i]["page"] for i in support}) == 50
    examples = []
    summary = Counter()
    for i in support:
        r = m["rows"][i]
        assert not r["test"] and r["split"] == "support"
        validate(r)
        xml = ROOT / r["reference"]
        notes = ET.parse(xml).findall("part/measure/note")
        for note in notes:
            for mark in note.findall("notations/tuplet"):
                if (mark.get("type") == "start" and note.findtext("type") == "eighth"
                        and note.findtext("time-modification/actual-notes") == "3"):
                    summary["eighth_starts"] += 1
                    summary["hidden"] += int(mark.get("show-number") == "none")
        cache = ROOT / r["cache"]
        assert sha(cache) == r["cache_sha256"]
        with np.load(cache) as z:
            images = [(z[f"im{j}"], None) for j in range(len(z.files)//2)]
            mapping = []
            y = derive(xml, images, visible_only=True, note_indices=mapping)
            for j, (im, _) in enumerate(images):
                labs = z[f"labels{j}"]
                assert np.array_equal(np.float32(y[j]).reshape(-1,10), labs)
                locations = marks(notes, mapping[j], labs)
                summary["printed_mark_spans"] += len(locations)
                objects = [(float(row[0]), float(row[1]), row[[2,3,4,5,6,7,9]].astype(int))
                           for row in labs]
                for e in objects:
                    if not eligible(e[2]):
                        continue
                    value = int(e[2][3] in TRIPLET)
                    summary["triplet" if value else "normal"] += 1
                    target = max([0]+[int(abs(u-e[0]) <= 48) for u in locations])
                    examples.append((*example(im, objects, e), value, target))
                # Additional crops train just the auxiliary mark detector.
                for u in locations:
                    examples.append((*example(im, objects, (u, 64, None)), -1, 1))
    assert (summary["triplet"], summary["normal"]) == (1199, 4060)
    assert (summary["eighth_starts"], summary["hidden"]) == (354, 209)
    return [torch.as_tensor(np.stack(v), device="cuda") for v in zip(*examples)], dict(summary)


class LocalRhythm(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
                                  nn.Conv2d(16, 24, 3, 1, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
                                  nn.Conv2d(24, 24, 3, 2, 1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.mark = nn.Sequential(nn.Conv2d(24, 16, 3, 1, 1), nn.SiLU(), nn.Conv2d(16, 1, 1))
        self.beam = nn.Sequential(nn.Conv2d(24, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
                                  nn.AdaptiveAvgPool2d((3, 6)), nn.Flatten(),
                                  nn.Linear(32*3*6, 48), nn.SiLU())
        self.spacing = nn.Sequential(nn.Conv1d(2, 12, 5, padding=2), nn.SiLU(),
                                     nn.Conv1d(12, 16, 7, stride=2, padding=3), nn.SiLU(),
                                     nn.AdaptiveMaxPool1d(6), nn.Flatten())
        self.output = nn.Sequential(nn.Linear(48+96+2, 48), nn.SiLU(), nn.Dropout(.2), nn.Linear(48, 1))

    def forward(self, x, spacing, y):
        h = self.stem(x)
        # Max over staff height avoids pretending we know a printed 3's height.
        column = self.mark(h).amax(2)[:, 0]
        close = column[:, 12:37].amax(1)
        evidence = torch.stack((close.sigmoid(), y.float()), 1)
        combined = torch.cat((self.beam(h), self.spacing(spacing), evidence), 1)
        return self.output(combined)[:, 0], close, column[:, 22:27].amax(1)


def schedule(pool, n):
    size = len(pool)
    assert size > 0
    chunks = [pool[torch.randperm(size, device=pool.device)]
              for _ in range((STEPS*n+size-1)//size)]
    return torch.cat(chunks)[:STEPS*n].reshape(STEPS,n)


def fit(support):
    data, summary = training(support)
    torch.manual_seed(SEED)
    model = LocalRhythm().cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.0001)
    start = time.monotonic()
    vals, seen = [], torch.zeros(len(data[0]), device="cuda", dtype=torch.bool)
    main = torch.where(data[3] >= 0)[0]
    marks_only = torch.where(data[3] < 0)[0]
    order = torch.cat([schedule(main, BATCH-12), schedule(marks_only, 12)], 1)
    assert len(order.flatten().unique()) == len(seen)
    for step in range(1, STEPS+1):
        idx = order[step-1]
        seen[idx] = True
        pic, spacing, y, target, label = [v[idx] for v in data]
        x = pic[:,None].float()/255
        # Staff-normalized inputs have nearly identical scale. Small shifts
        # model the difference between reference and predicted note centers.
        jitter = torch.rand(BATCH, 4, device=x.device)*2-1
        t = x.new_zeros((BATCH,2,3))
        t[:,0,0] = 1+.08*jitter[:,0]
        t[:,1,1] = 1+.025*jitter[:,1]
        t[:,0,2] = .025*jitter[:,2]
        t[:,1,2] = .035*jitter[:,3]
        x = F.grid_sample(x, F.affine_grid(t, x.shape, align_corners=False), align_corners=False)
        x = (x*(1+jitter[:,0,None,None,None]*.18)+torch.randn_like(x)*.02).clamp_(0,1)
        spacing = spacing*(torch.rand_like(spacing)>.10)
        logits, close, center = model(x, spacing, y)
        direct = F.binary_cross_entropy_with_logits(logits[:-12], target[:-12].float())
        mark_loss = F.binary_cross_entropy_with_logits(
            torch.cat((close[:-12], center[-12:])), label.float())
        loss = direct+.6*mark_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        sched.step()
        vals.append(torch.stack((direct.detach(),mark_loss.detach())))
        if step % 150 == 0:
            print("step", step, torch.stack(vals[-150:]).mean(0).tolist(), flush=True)
    assert seen.all()
    assert torch.isfinite(torch.stack(vals)).all()
    torch.save(model.state_dict(), MODEL)
    save(OUT / "fit.json", dict(**summary, steps=STEPS, batch=BATCH, seconds=time.monotonic()-start,
                               parameters=sum(p.numel() for p in model.parameters()), checkpoint=sha(MODEL),
                               seen=int(seen.sum().item()), losses=torch.stack(vals).tolist(),
                               protocol=sha(PROTOCOL)))


def revise(e, prob):
    assert eligible(e[-1])
    attrs = list(e[-1])
    if prob < UNCHANGED[0]:
        attrs[3] = 0
    elif prob > UNCHANGED[1] and attrs[3] == 0:
        attrs[3] = TRIPLET[0]
    pitch, duration = attrs_to_event(attrs, e[5])
    assert pitch == e[1]
    return [e[0], pitch, str(duration), *e[3:6], attrs]


@torch.inference_mode()
def predict(model, members, arm, panel):
    source = baseline(panel, arm)
    choices = load(source)
    assert choices.keys() == {r["id"] for r in members}
    todo, ids, edits = [], [], []
    for r in members:
        i = r["id"]
        assert r["panel"] == panel and sha(ROOT / r["image"]) == r["image_sha256"]
        for j, (image, _) in enumerate(strips(ROOT/r["image"], True, False, True)):
            notes = [(n, e) for n, e in enumerate(choices[i]) if e[3] == j]
            objects = [(e[4],e[5],e[-1]) for _,e in notes]
            for n, e in notes:
                if eligible(e[-1]):
                    ids.append((i,n))
                    todo.append(example(image, objects, (e[4], e[5], e[-1])))
    assert len(ids) == sum(eligible(e[-1]) for group in choices.values() for e in group)
    for start in range(0,len(todo),128):
        x, spacing, y = [torch.as_tensor(np.stack(v), device="cuda")
                         for v in zip(*todo[start:start+128])]
        scores = model(x[:,None].float()/255, spacing, y)[0].sigmoid().tolist()
        for (i,n), s in zip(ids[start:start+128], scores, strict=True):
            before = choices[i][n]
            after = revise(before, s)
            if before != after:
                edits.append([i,n,before[2],after[2],s])
                choices[i][n] = after
    dest = OUT/panel/arm
    save(dest/"rhythm.json", choices)
    save(dest/"edits.json", dict(candidates=len(ids), edits=edits, source=sha(source),
                                 result=sha(dest/"rhythm.json"), model=sha(MODEL)))
    print(panel, arm, "examined",len(ids),"revised",len(edits),flush=True)


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    dev = load(DEV)
    assert dev["driver"] == sha(ROOT/"tools/eventnet_dual_dev.py")
    cfg = dict(driver=sha(Path(__file__)), development=sha(DEV), steps=STEPS, seed=SEED, batch=BATCH,
               retain_band=list(UNCHANGED), primary="event_f1", additional="duration_f1 and 1/3 events",
               origin={f"{p}/{a}":sha(baseline(p,a)) for p in ("dev30","dev70") for a in MODELS})
    cfg["sampler"] = "independent shuffled cycles covering both sets"
    path = PROTOCOL
    if path.exists():
        assert load(path) == cfg
    else:
        save(path,cfg)
    if not (OUT / "fit.json").exists():
        assert not MODEL.exists()
        fit(dev["support"])
    meta = load(OUT / "fit.json")
    assert meta["checkpoint"] == sha(MODEL) and meta["protocol"] == sha(path)
    model = LocalRhythm().cuda().eval()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    for panel in ("dev30","dev70"):
        for arm in MODELS:
            result = OUT/panel/arm/"edits.json"
            if not result.exists():
                predict(model, dev[panel], arm, panel)
            done = load(result)
            assert done["source"] == sha(baseline(panel,arm)) and done["model"] == sha(MODEL)
            assert done["result"] == sha(result.parent/"rhythm.json")


if __name__ == "__main__":
    run()
