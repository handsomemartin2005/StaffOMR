"""Read beam connections between nearby noteheads on a normalized staff."""

from collections import defaultdict
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
from torch import nn

from staff_query_data import HEIGHT, SPACE, TYPES


LEVELS = 4


def beam_inputs(strip, events, pairs):
    """Resample the inter-note corridor and retain the original horizontal gap."""
    if not len(pairs):
        return np.empty((0, 3, HEIGHT, 32), np.uint8)
    start, stop = ([events[i] for i in pairs[:, col]] for col in (0, 1))
    x0 = np.float32([event["x"] for event in start])
    x1 = np.float32([event["x"] for event in stop])
    width = np.maximum(x1-x0, SPACE)
    x = x0[:, None] - SPACE + np.linspace(0, 1, 32, dtype=np.float32) * (width[:, None] + 2*SPACE)
    shape = (len(pairs), HEIGHT, 32)
    mx = np.broadcast_to(x[:, None, :], shape).copy()
    my = np.broadcast_to(np.arange(HEIGHT, dtype=np.float32)[None, :, None], shape).copy()
    # Remap in chunks to stay below OpenCV's signed-short image dimension limit.
    pixels = np.concatenate([cv2.remap(strip, a.reshape(-1, 32), b.reshape(-1, 32), cv2.INTER_LINEAR)
                             .reshape(-1, HEIGHT, 32) for a, b in zip(np.array_split(mx, len(pairs)//128+1),
                                                                    np.array_split(my, len(pairs)//128+1), strict=True)])
    y0 = np.float32([event["y"] for event in start])
    y1 = np.float32([event["y"] for event in stop])
    note_y = y0[:, None] + ((x - x0[:, None]) / width[:, None]).clip(0, 1) * (y1-y0)[:, None]
    note_line = np.uint8(np.abs(my - note_y[:, None]) <= 1) * 255
    gap = np.broadcast_to(np.uint8((width / (12*SPACE)).clip(0, 1)*255)[:, None, None], shape)
    return np.stack((pixels, note_line, gap), axis=1)


def beam_model():
    return nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.BatchNorm2d(16), nn.SiLU(),
                         nn.Conv2d(16, 24, 3, 2, 1), nn.BatchNorm2d(24), nn.SiLU(),
                         nn.Conv2d(24, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU(),
                         nn.AdaptiveAvgPool2d((8, 2)), nn.Flatten(), nn.Linear(512, 48),
                         nn.SiLU(), nn.Linear(48, LEVELS))


class BeamRelations:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.model = beam_model().eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["threshold"]

    @torch.inference_mode()
    def write(self, strip, timeline, event_by_note):
        # Chord members share a beam. Place the marking on the leading XML note.
        notes = [notes[0] for _, _, notes in timeline]
        events = [event_by_note[note] for note in notes]
        levels = np.asarray([max(0, 4 - TYPES.index(note.findtext("type")))
                             if note.find("pitch") is not None else 0 for note in notes])
        pairs = np.asarray([(i-1, i) for i in range(1, len(notes))
                            if min(levels[i-1], levels[i]) and 0 < events[i]["x"]-events[i-1]["x"] <= 12*SPACE],
                           dtype=np.int64).reshape(-1, 2)
        links = defaultdict(set)
        if not len(pairs):
            return links
        probabilities = self.model(torch.from_numpy(beam_inputs(strip, events, pairs)).float()/255).sigmoid().numpy()
        for (left, right), probability in zip(pairs, probabilities, strict=True):
            for level in range(min(levels[left], levels[right], LEVELS)):
                if probability[level] < self.threshold[level]:
                    break
                links[level+1].add((int(left), int(right)))
        for level, edges in links.items():
            previous = {right for _, right in edges}
            following = {left for left, _ in edges}
            for index in sorted(previous | following):
                status = "continue" if index in previous and index in following else "end" if index in previous else "begin"
                ET.SubElement(notes[index], "beam", number=str(level)).text = status
        return links
