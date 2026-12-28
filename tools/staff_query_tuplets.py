"""Staff-relative triplet span recognition for the sparse B1 event decoder."""
from fractions import Fraction

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_data import MID, RATIOS, TYPES
from staff_query_model import DIM, SparseEventInteraction


TRIPLET = RATIOS.index((3, 2))
TRIPLET_RATIOS = tuple(i for i, (actual, normal) in enumerate(RATIOS)
                       if Fraction(normal, actual) == Fraction(2, 3))


class TupletHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.SiLU(),
                                    nn.Conv2d(16, 24, 5, stride=2, padding=2), nn.SiLU(),
                                    nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                    nn.AdaptiveAvgPool2d((6, 3)), nn.Flatten())
        self.project = nn.Sequential(nn.Linear(24 * 18 + 80 + len(TYPES) + 4, 80),
                                     nn.LayerNorm(80), nn.SiLU())
        self.context = SparseEventInteraction()
        self.event = nn.Linear(80, 1)
        self.span = nn.Sequential(nn.Linear(243, 80), nn.SiLU(), nn.Linear(80, 1))
        self.member = nn.Linear(80, 32)
        self.span_members = nn.Linear(243, 32)

    def forward(self, data):
        xy = data["xy"]
        x, y = xy.unbind(1)
        position = torch.stack(((y * 4 - MID) / 32, data["confidence"],
                                data["hand"], (data["original"] < 0).float()), 1)
        lengths = F.one_hot(data["duration_original"][:, 0], len(TYPES))
        image = self.visual(data["rhythm_pixels"][:, None].float() / 255)
        initial = self.project(torch.cat((image, data["hidden"].float(), lengths, position), 1))
        features = self.context(initial, torch.stack((torch.zeros_like(x), y, x), 1), 1)
        event = self.event(features)[:, 0]
        columns, inverse = torch.unique(x, sorted=True, return_inverse=True)
        counts = torch.bincount(inverse, minlength=len(columns))
        pooled = features.new_zeros((len(columns), features.shape[1]))
        pooled.index_add_(0, inverse, features)
        pooled = pooled / counts[:, None]
        starts, stops = torch.triu_indices(len(columns), len(columns), offset=1, device=x.device)
        widths = columns[stops] - columns[starts]
        eligible = (stops - starts <= 8) & (widths <= 48)
        starts, stops, widths = starts[eligible], stops[eligible], widths[eligible]
        inside = (inverse[None] >= starts[:, None]) & (inverse[None] <= stops[:, None])
        segment = inside.to(features.dtype)
        mean = (segment @ features) / segment.sum(1)[:, None]
        interval = torch.cat((pooled[starts], mean, pooled[stops],
                              torch.stack((widths/48, (stops-starts)/8, segment.sum(1)/16), 1)), 1)
        span = self.span(interval)[:, 0]
        members = self.span_members(interval) @ self.member(features).T / 32**.5 + event[None]
        return event, span, members, inside, columns[starts], columns[stops]


class TupletMarkHead(nn.Module):
    def __init__(self, use_marks=True):
        super().__init__()
        self.use_marks = use_marks
        self.events = TupletHead()
        self.numeral = nn.Sequential(nn.Conv2d(1, 24, 5, stride=2, padding=2), nn.SiLU(),
                                     nn.Conv2d(24, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.numeral[-1].bias, -3)
        self.combine = nn.Linear(3, 1)
        with torch.no_grad():
            self.combine.weight.copy_(torch.tensor([[1., .5, 1.]]))
            self.combine.bias.zero_()

    def forward(self, data):
        output = self.events(data)
        if not self.use_marks:
            return output, None
        pixels = data["staff_pixels"][None, None].float() / 255
        marks = self.numeral(pixels)[0, 0]
        event, span, membership, inside, start, stop = output
        x = torch.arange(marks.shape[1], device=marks.device) * 2
        # Glyph centers can move off the midpoint when notes have unequal spacing.
        within = (x >= start[:, None]*4-2) & (x <= stop[:, None]*4+2)
        middle = (start + stop)*2
        scale = ((stop - start)*2).clamp_min(4)
        deviation = (x[None] - middle[:, None]).abs() / scale[:, None]
        column = marks.amax(0)
        evidence = (column - 1.5*deviation).masked_fill(~within, -20).amax(1)
        centered = (column - 4*deviation).masked_fill(~within, -20).amax(1)
        support = torch.stack((span, evidence, centered), 1)
        adjusted = self.combine(support).squeeze(1)
        return (event, adjusted, membership, inside, start, stop), marks


def with_ratio_evidence(output, event_logits, weight):
    event, span, members, inside, starts, stops = output
    heads = dict(zip(DIM, event_logits.float().split(tuple(DIM.values()), dim=1), strict=True))
    probability = heads["ratio"].softmax(1)[:, TRIPLET_RATIOS].sum(1)
    mask = inside & (members >= 0)
    evidence = (mask.float() @ probability) / mask.sum(1).clamp_min(1)
    return event, span + weight * (2 * evidence - 1), members, inside, starts, stops


def select_members(output, xy, threshold, structured, *, allow_parallel=False):
    event, span, members, inside, starts, stops = output
    if not structured:
        return event.sigmoid().cpu().numpy() >= threshold
    confidence = span.sigmoid().cpu().numpy()
    x = xy[:, 0].cpu().numpy()
    start, stop = starts.cpu().numpy(), stops.cpu().numpy()
    member_mask = (inside & (members >= 0)).cpu().numpy()
    if allow_parallel:
        # Voices can have simultaneous tuplets. Two groups conflict when
        # they claim the same event, even if their horizontal spans also overlap.
        occupied = np.zeros(len(x), dtype=bool)
        for i in np.argsort(-confidence, kind="stable"):
            if confidence[i] <= threshold:
                break
            mask = member_mask[i]
            if (occupied & mask).any():
                continue
            if (mask & (x == start[i])).any() and (mask & (x == stop[i])).any():
                occupied |= mask
        return occupied
    intervals = []
    for i in np.argsort(stop, kind="stable"):
        if confidence[i] <= threshold:
            continue
        mask = member_mask[i]
        if not ((mask & (x == start[i])).any() and (mask & (x == stop[i])).any()):
            continue
        intervals.append((start[i], stop[i], float(confidence[i] - threshold), mask))
    # Weighted interval scheduling chooses one compatible set of groups per staff.
    stop_order = np.asarray([row[1] for row in intervals])
    best = [0.]
    history = [0]
    for i, (left, _, weight, _) in enumerate(intervals):
        predecessor = int(np.searchsorted(stop_order, left, side="left"))
        candidate = best[predecessor] + weight
        choose = candidate > best[-1]
        best.append(candidate if choose else best[-1])
        history.append(predecessor if choose else i)
    selected = np.zeros(len(x), dtype=bool)
    end = len(intervals)
    while end:
        predecessor = history[end]
        row = intervals[end - 1]
        if best[end] > best[end - 1]:
            selected |= row[3]
        end = predecessor
    return selected


def apply_tuplets(events, selected, set_duration):
    for event, apply in zip(events, selected, strict=True):
        attributes = event["attributes"]
        if apply and attributes[3] == 0 and not attributes[6]:
            set_duration(event, [attributes[1], attributes[2], TRIPLET, attributes[6]])


def ratio_features(output, marks, data, selected):
    event, span, members, inside, starts, stops = output
    typ, _, raw_ratio, grace = data["duration_original"].unbind(1)
    selected = torch.as_tensor(selected, device=event.device)
    supported_ratio = torch.isin(raw_ratio, raw_ratio.new_tensor(TRIPLET_RATIOS))
    current = supported_ratio | (selected & (raw_ratio == 0) & ~grace.bool())
    eligible = ((raw_ratio == 0) | supported_ratio) & ~grace.bool()
    interval_features = event.new_zeros((len(event), 3))
    if len(span):
        x = torch.arange(marks.shape[1], device=marks.device)*2
        middle = (starts + stops)*2
        distance = (x[None] - middle[:, None]).abs() / ((stops-starts)*2).clamp_min(4)[:, None]
        within = (x >= starts[:, None]*4-2) & (x <= stops[:, None]*4+2)
        numeral = (marks.amax(0) - 4*distance).masked_fill(~within, -20).amax(1).sigmoid()
        probability = (span.sigmoid()[:, None] * members.sigmoid()).masked_fill(~inside, 0)
        interval_features = torch.stack((probability.amax(0),
                                         (probability * numeral[:, None]).amax(0),
                                         (members.sigmoid() * numeral[:, None]).masked_fill(~inside, 0).amax(0)), 1)
    features = torch.cat((event.sigmoid()[:, None], interval_features,
                          torch.stack((supported_ratio, current, data["original"] < 0), 1),
                          data["confidence"][:, None], F.one_hot(typ, len(TYPES))), 1)
    return features, current, eligible


class TupletRatioFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(8 + len(TYPES), 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.score(features)[:, 0]


def ratio_changes(probability, current, eligible, thresholds):
    add = eligible & ~current & (probability >= thresholds["add"])
    remove = eligible & current & (1-probability >= thresholds["remove"])
    return add, remove


class TupletGroupFusion(nn.Module):
    """Share a ratio posterior over the members of each proposed span."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.score(features).squeeze(1)


def group_ratio_features(output, marks, data, durations):
    event, span, membership, inside, start, stop = output
    typ, _, ratio, grace = durations.unbind(1)
    current = torch.isin(ratio, ratio.new_tensor(TRIPLET_RATIOS))
    eligible = (current | (ratio == 0)) & (grace == 0)
    x = data["xy"][:, 0]
    columns = torch.unique(x, sorted=True)
    column_count = torch.searchsorted(columns, stop)-torch.searchsorted(columns, start)+1
    learned = inside & (membership >= 0) & eligible
    has_start = (learned & (x[None] == start[:, None])).any(1)
    has_stop = (learned & (x[None] == stop[:, None])).any(1)
    # The full-span proposal retains ordinary three-onset groups when the learned
    # member head misses a note. Other spans rely on the learned member mask.
    ordinary = column_count == 3
    keep = has_start & has_stop
    masks = torch.cat((learned[keep], inside[ordinary] & eligible), 0)
    take = torch.cat((torch.where(keep)[0], torch.where(ordinary)[0]))
    mode = torch.cat((torch.zeros_like(start[keep]), torch.ones_like(start[ordinary])))
    size = masks.sum(1)
    keep = size >= 2
    masks, take, mode, size = masks[keep], take[keep], mode[keep], size[keep]
    if not len(masks):
        return event.new_empty((0, 14)), masks, current, eligible
    first, last = start[take], stop[take]
    mark_x = torch.arange(marks.shape[1], device=x.device)*2
    deviation = (mark_x[None]-(first+last)[:, None]*2).abs() / ((last-first)*2).clamp_min(4)[:, None]
    within = (mark_x >= first[:, None]*4-2) & (mark_x <= last[:, None]*4+2)
    glyph = (marks.amax(0) - 4*deviation).masked_fill(~within, -20).amax(1).sigmoid()
    weights = masks.float() / size[:, None]
    mean_event = weights @ event.sigmoid()
    mean_current = weights @ current.float()
    attributes = dict(zip(DIM, data["event_logits"].float().split(tuple(DIM.values()), dim=1), strict=True))
    ratio_logits = attributes["ratio"]
    raw_triplet = ratio_logits.softmax(1)[:, TRIPLET_RATIOS].sum(1)
    mean_raw = weights @ raw_triplet
    peak_raw = raw_triplet.masked_fill(~masks, 0).amax(1)
    mean_member = (weights*membership[take].sigmoid()).sum(1)
    positions = data["xy"][:, 1].float()
    vertical_spread = positions.masked_fill(~masks, -100).amax(1)-positions.masked_fill(~masks, 100).amin(1)
    features = torch.stack((span[take].sigmoid(), glyph, mean_event, mean_current, mean_raw, peak_raw,
                            mean_member, (last-first)/48, column_count[take]/9, size/12, mode.float(),
                            weights @ typ.float()/7, weights @ data["confidence"], vertical_spread/16), 1)
    return features, masks, current, eligible


def group_event_probability(logits, masks):
    if not len(logits):
        return logits.new_full((masks.shape[1],), .5)
    probability = logits.sigmoid()[:, None].masked_fill(~masks, 0).amax(0)
    return torch.where(masks.any(0), probability, .5)
