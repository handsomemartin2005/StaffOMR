"""RIGOR-B1 inference with an optional sparse event decoder."""
import hashlib
import json

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adaptive_staff_alter import apply_gate
from staff_full_header import KeyNet, fit_canvas, native_crop
from staff_query_data import HEIGHT, LETTERS, MID, OUT, SPACE, strips
from staff_query_glimpse import original_ink
from staff_query_model import CLEF_BASES, WIDTH, EventNet, attrs_to_event
from staff_query_repaired import RepairedReader
from staff_query_weak import inputs


H1_BASES = [*CLEF_BASES, 28, 20]
EVENT_CHECKPOINT = OUT / "events/best.pt"


class B1Reader:
    def __init__(self, *, with_events=False, reader=None):
        self.reader = reader if reader is not None else RepairedReader()
        rule = json.loads((OUT / "selective_base/rule.json").read_bytes())
        path = OUT / "clef_training/H1.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != rule["h1_sha256"]:
            raise ValueError(f"Unexpected H1 checkpoint: {path}")
        self.h1 = KeyNet()
        self.h1.clef = nn.Linear(self.h1.clef.in_features, len(H1_BASES))
        self.h1.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.h1.cuda().eval()
        self.event_model = None
        if with_events:
            weights = torch.load(EVENT_CHECKPOINT, map_location="cpu", weights_only=True)
            self.event_model = EventNet(sparse_events=True, pitch_grammar=True)
            self.event_model.load_state_dict(weights["model"])
            self.event_model.cuda().eval()

    @torch.inference_mode()
    def predict(self, path, *, decoder="b1", return_context=False, include_weak=False,
                rhythm_context=False, capture_event_pitch=False):
        if decoder not in ("b1", "events"):
            raise ValueError(f"Unknown B1 decoder: {decoder}")
        if decoder == "events" and self.event_model is None:
            raise ValueError("Load the sparse event checkpoint to use the events decoder")
        if include_weak and (not return_context or decoder != "b1"):
            raise ValueError("Weak proposals require the B1 event context")
        if capture_event_pitch and (not return_context or decoder != "b1"):
            raise ValueError("The event posterior requires the B1 event context")
        events, headers, probability = self.reader.read(path, include_weak=include_weak,
                                                       capture_event_pitch=capture_event_pitch)
        if not events:
            return (events, [], probability >= .5) if return_context else events
        hand = probability >= .5
        sections = strips(path, True, hand, with_warp=True)
        ink = original_ink(cv2.imread(str(path), 0))
        domain = "hand" if hand else "print"
        base = self.reader.base
        expert, threshold = (base.hand, base.hand_threshold) if hand else (base.model, base.threshold)
        grouped = {staff: [] for staff in range(1, len(sections) + 1)}
        context = []
        for event in events:
            grouped[event["staff"]].append(event)

        for staff, ((im, geometry), header) in enumerate(zip(sections, headers, strict=True), 1):
            candidates = grouped[staff]
            if include_weak:
                weak = [e for e in candidates if not e["kept"] and e["confidence"] >= .09]
                best = sorted(weak, key=lambda e: e["confidence"], reverse=True)[:96]
                selected = {id(e) for e in best}
                candidates = [e for e in candidates if e["kept"] or id(e) in selected]
            if not candidates:
                continue
            crop, _ = native_crop(ink, im, geometry)
            canvas, width = fit_canvas(crop, 96, 512)
            clef_logits = self.h1(torch.as_tensor(canvas[None], device="cuda"),
                                  torch.tensor([width], device="cuda"))[2][0]
            clef = H1_BASES[int(clef_logits.argmax())]
            xy = np.asarray([(event["x"], event["y"]) for event in candidates])
            key = header["C"]
            if decoder == "events":
                alterations, duration_attrs = self.decode_events(im, ink, geometry, xy, clef, key)
            else:
                alterations, hidden = self.decode_b1(expert, im, ink, geometry, xy, candidates,
                                                     threshold, staff, len(sections), domain, clef, key)
                duration_attrs = None
                if return_context:
                    context.append(dict(events=candidates, geometry=geometry, hidden=hidden,
                                        clef=clef_logits.cpu().numpy(), key=key,
                                        pixels=event_patches(ink, xy, geometry)))
                    if capture_event_pitch and "event_pitch" in candidates[0]:
                        context[-1]["event_pitch"] = np.stack([event.pop("event_pitch") for event in candidates])
                        context[-1]["event_logits"] = np.stack([event.pop("event_logits") for event in candidates])
                    if rhythm_context:
                        context[-1]["staff_pixels"] = im
                        context[-1]["rhythm_pixels"] = event_patches(
                            ink, xy, geometry, x_radius=24, y_radius=36, step=1)
            for index, (event, alter) in enumerate(zip(candidates, alterations, strict=True)):
                row = event["attributes"]
                row[4] = int(alter)
                if clef in CLEF_BASES and decoder == "events":
                    row[5] = CLEF_BASES.index(clef)
                if duration_attrs is not None:
                    for name, column in (("typ", 1), ("dots", 2), ("ratio", 3), ("grace", 6)):
                        row[column] = int(duration_attrs[name][index])
                    event["duration"] = str(attrs_to_event(row, event["y"])[1])
                if event["pitch"] != "R":
                    pitch = clef + (MID + 2 * SPACE - event["y"]) // 4
                    event["pitch"] = f"{LETTERS[pitch % 7]}{int(alter) - 2}@{pitch // 7}"
        if include_weak:
            events = [e for e in events if e["kept"]]
        if decoder == "b1":
            apply_gate(events, [header["C"] for header in headers], path, hand)
        return (events, context, hand) if return_context else events

    def decode_b1(self, expert, im, ink, geometry, xy, events, threshold, staff, nstaff,
                  domain, clef, key):
        tile, indices = candidate_tiles(im, xy)
        memory = tile.new_zeros((len(tile), 8, 384))
        with expert.memory.register_forward_hook(lambda layer, args, output: torch.zeros_like(output)):
            _, attrs, hidden = expert(tile, memory, return_features=True)[:3]
        index = tuple(indices.T)
        old = torch.stack([value.argmax(1)[index] for value in attrs.values()], dim=1)
        fixed = dict(xy=xy, confidence=np.asarray([event["confidence"] for event in events]),
                     attrs=old.cpu().numpy(), hidden=hidden.permute(0, 2, 3, 1)[index].cpu().numpy())
        data = inputs(expert, im, memory[:1], threshold, ink, geometry, staff, nstaff,
                      candidates=fixed)
        head = self.reader.reader.old.head
        letters = (clef + (MID + 2 * SPACE) // 4 - indices[:, 1]) % 7
        wide = torch.as_tensor(data["wide"], device=tile.device)[:, None].float()/255
        hidden = torch.as_tensor(data["hidden"], device=tile.device).float()
        position = torch.as_tensor(data["geometry"], device=tile.device).float()
        local = head.local(torch.cat((head.glyph(wide), hidden, F.one_hot(letters, 7).float(),
                                      position), dim=1))
        confidence, alteration = ((head.keymap[key + 7, letters] + .06).log()
                                  + local).softmax(1).max(1)
        chosen = torch.where(confidence >= self.reader.reader.old.cuts[domain], alteration, old[:, 4])
        return chosen.cpu().numpy(), data["hidden"]


    def decode_events(self, im, ink, geometry, xy, clef, key):
        tiles, indices = candidate_tiles(im, xy)
        left, middle, scale, warp = geometry
        x = np.arange(2 * im.shape[1], dtype=np.float32) / 2
        y = np.arange(2 * HEIGHT, dtype=np.float32) / 2
        shift = np.zeros_like(x) if warp is None else np.interp(x, np.arange(len(warp)), warp)
        map_x = np.broadcast_to(left + x / scale, (len(y), len(x))).astype(np.float32)
        map_y = (middle + (y[:, None] + shift - MID) / scale).astype(np.float32)
        high = cv2.remap(ink, map_x, map_y, cv2.INTER_LINEAR)
        native, _ = candidate_tiles(high, xy, scale=2)
        memory = self.reader.base.header([im]).expand(len(tiles), -1, -1)
        _, _, features, native_features = self.event_model(tiles, memory, return_features=True,
                                                           native=native)
        attrs, _ = self.event_model.event_attributes(features, indices, native_features,
                                                     signature=(clef, key), native_scale=2)
        classes = {name: logits.argmax(1).cpu().numpy() for name, logits in attrs.items()}
        return classes["alter"], classes


def event_patches(ink, xy, geometry, x_radius=16, y_radius=12, step=.5):
    """Sample event-centered patches in staff units from the input image."""
    left, middle, scale, warp = geometry
    offset_x = np.arange(-x_radius, x_radius + 1, step, dtype=np.float32)
    offset_y = np.arange(-y_radius, y_radius + 1, step, dtype=np.float32)
    result = []
    for start in range(0, len(xy), 128):
        chunk = xy[start:start+128]
        x = chunk[:, 0, None] + offset_x
        y = chunk[:, 1, None, None] + offset_y[None, :, None]
        shift = 0 if warp is None else np.interp(x, np.arange(len(warp)), warp)[:, None, :]
        map_y = np.broadcast_to(middle + (y + shift - MID) / scale,
                                (len(chunk), len(offset_y), len(offset_x))).astype(np.float32)
        map_x = np.broadcast_to(left + x[:, None, :] / scale, map_y.shape).astype(np.float32)
        pixels = cv2.remap(ink, map_x.reshape(-1, len(offset_x)),
                           map_y.reshape(-1, len(offset_x)), cv2.INTER_LINEAR)
        result.append(pixels.reshape(map_x.shape))
    return np.concatenate(result)

def candidate_tiles(image, xy, scale=1):
    stride = WIDTH - 64
    padded = np.pad(image, ((0, 0), (32 * scale, WIDTH * scale)))
    values = np.stack([padded[:, start:start + WIDTH * scale]
                       for start in range(0, image.shape[1], stride * scale)])
    tiles = torch.as_tensor(values, device="cuda")[:, None].float()/255
    x, y = (xy // 4).T
    columns = torch.as_tensor(np.stack((x // (stride // 4), y, x % (stride // 4) + 8), axis=1),
                              device=tiles.device)
    return tiles, columns
