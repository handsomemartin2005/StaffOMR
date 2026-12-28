"""Small event readout and deterministic two-staff MusicXML assembly."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
from torch import nn

from staff_query_data import MID, SPACE, strips
from staff_query_evaluate import score_xml
from staff_query_glimpse import original_ink
from staff_query_piano_structure import system_bars, clef_base, write_clef, shared_onsets

# One readout per note. Voice slots are local to the physical staff.
BAR_LENGTHS = (1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5., 6., 8., 12., 16.)
SIZES = (4, 2, 3, 5, 5, 128, len(BAR_LENGTHS))


def readout(width):
    return nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, sum(SIZES)))


def features(strip, events):
    """Use the same staff coordinates as EventNet. Context is confined to one bar."""
    x = np.array([e['x'] for e in events])
    y = np.array([e['y'] for e in events])
    dx = (x[None, :] - x[:, None]) / SPACE
    dy = (y[None, :] - y[:, None]) / SPACE
    duration = np.array([float(Fraction(e['duration'])) for e in events])
    nearby = (abs(dx) <= .75) & ~np.eye(len(x), dtype=bool)
    same = nearby & (duration[:, None] == duration[None, :])
    rest = [e['pitch'] == 'R' for e in events]
    bar_x = np.asarray([e.get('bar_x', a/max(strip.shape[1]-1,1)) for a,e in zip(x,events,strict=True)])
    values = [rest, np.log2(.125 + duration), (y-MID)/SPACE, duration == 0, bar_x,
              (nearby & ~same).sum(1), (same & (dy > 0)).sum(1), (same & (dy < 0)).sum(1)]
    for sign in (-1, 1):
        gap = np.where(dx*sign > .75, dx*sign, 16)
        nearest = gap.argmin(1)
        values.extend([gap.min(1).clip(0, 10), dy[np.arange(len(x)), nearest].clip(-6, 6),
                       np.where(same & (dy*sign > 0), abs(dx), 2).min(1)])
    # Project ink in narrow bands above/below the notehead, preserving stems and beam density.
    padded = np.pad(strip, ((52, 52), (28, 28)))
    patches = np.stack([padded[round(b)+4:round(b)+100, round(a)+4:round(a)+52]
                        for a,b in zip(x,y,strict=True)])
    pooled = patches.reshape(len(x), 12, 8, 8, 6).mean((2, 4)) / 255
    for region in (patches[:, 17:43, 15:33], patches[:, 53:79, 15:33]):
        values.extend(region.mean(1).reshape(len(x), 6, 3).max(2).T/255)
    return np.column_stack([*values, pooled.reshape(len(x), -1)]).astype('float32')


def split_system(image, events, sections):
    geometry = [v[1] for v in sections]
    bars = system_bars(original_ink(cv2.imread(str(image), 0)), geometry)
    spacing = np.median([SPACE / t[2] for t in geometry])
    start = max(t[0] for t in geometry)
    end = min(t[0] + (im.shape[1]-1)/t[2] for im,t in sections)
    bars = bars[(bars > start+2*spacing) & (bars < end-2*spacing)]
    # Collapse adjacent strokes of a double barline before assigning either staff.
    bounds = [np.mean(group) for group in np.split(bars, np.flatnonzero(np.diff(bars)>1.5*spacing)+1) if group.size]
    groups = [defaultdict(list) for _ in range(len(bounds)+1)]
    for event in events:
        staff = event['staff']
        left, _, scale = geometry[staff-1][:3]
        index = np.searchsorted(bounds, left + event['x']/scale)
        bar_left = start if index == 0 else bounds[index-1]
        bar_right = end if index == len(bounds) else bounds[index]
        event['bar_x'] = float(np.clip((left+event['x']/scale-bar_left)/max(bar_right-bar_left,1),0,1))
        groups[index][staff].append(event)
    return groups


def arrange(image, events, model=None, *, notation=True, sections=None):
    """Recover bars, shared onsets, chords, voice lanes, stems and beams."""
    flat = score_xml(events)
    if sections is None:
        sections = strips(image, True, False)
    if len(sections) != 2 or not events or any(e['staff'] not in (1,2) for e in events):
        return flat
    ordered = sorted(events, key=lambda e: (e['staff'], e['x'], e['y']))
    rows = [dict(event, note=note) for event,note in zip(ordered, flat.findall('part/measure/note'), strict=True)]
    for event in rows:
        chord = event['note'].find('chord')
        if chord is not None:
            event['note'].remove(chord)
    sections_by_bar = split_system(image, rows, sections)
    geometry = [section[1] for section in sections]
    spacing = float(np.median([SPACE/transform[2] for transform in geometry]))
    divisions = lcm(*(Fraction(e['duration']).denominator for e in rows),
                    128*lcm(*(Fraction(str(value)).denominator for value in BAR_LENGTHS)))
    root = ET.Element('score-partwise', version='4.0')
    part_list = ET.SubElement(root,'part-list')
    ET.SubElement(ET.SubElement(part_list,'score-part',id='P1'),'part-name').text='Piano'
    part = ET.SubElement(root,'part',id='P1')
    for measure_number, staff_events in enumerate(sections_by_bar,1):
        bar = ET.SubElement(part,'measure',number=str(measure_number))
        if measure_number==1:
            attributes = ET.SubElement(bar,'attributes')
            ET.SubElement(attributes,'divisions').text=str(divisions)
            ET.SubElement(attributes,'staves').text='2'
            for staff in (1,2):
                write_clef(attributes,staff,clef_base([e for e in rows if e['staff']==staff]))
        rel = {}
        measure_rows = []
        for staff, sequence in sorted(staff_events.items()):
            labels = [None]*len(sequence)
            if model is not None:
                x = torch.from_numpy(features(sections[staff-1][0],sequence))
                with torch.inference_mode():
                    parts = model(x).split(SIZES,dim=1)
                    labels = torch.stack([head.argmax(1) for head in parts],1).tolist()
            for event,label in zip(sequence,labels,strict=True):
                note = event['note']
                event_x = geometry[staff-1][0]+event['x']/geometry[staff-1][2]
                event['_voice'] = 0 if label is None else int(label[0])
                event['_label'] = label
                rel[note] = (event,label)
                measure_rows.append((event_x,staff,event,note))
        # The learned chord continuation helps the geometric clock preserve voice-specific slots.
        if model is not None:
            for staff,sequence in staff_events.items():
                for previous,current in zip(sequence,sequence[1:]):
                    label=current['_label']
                    if (label[1] and current['_voice']==previous['_voice']
                            and current['pitch']!='R' and previous['pitch']!='R'
                            and current['duration']==previous['duration']
                            and current['x']-previous['x']<=6):
                        ET.SubElement(current['note'],'chord')
        if model is None:
            timeline = shared_onsets(measure_rows,spacing,divisions)
        else:
            meter_votes=Counter(event['_label'][6] for sequence in staff_events.values() for event in sequence)
            bar_length=BAR_LENGTHS[meter_votes.most_common(1)[0][0]] if meter_votes else 4.
            meter=Fraction(str(bar_length))
            by_tick=defaultdict(list)
            for staff,sequence in staff_events.items():
                previous={}
                for event in sequence:
                    label=event['_label']
                    voice=int(label[0])
                    tick=round(label[5]/128*float(meter)*divisions)
                    if label[1] and voice in previous and event['x']-previous[voice][0]<=6:
                        tick=previous[voice][1]
                    else:
                        tick=max(previous.get(voice,(0,0))[1],tick)
                    previous[voice]=(event['x'],tick)
                    duration=int(Fraction(event['duration'])*divisions)
                    by_tick[tick].append((staff,duration,event['note']))
            ordered_ticks=sorted(by_tick)
            tolerance=max(1,round(float(meter)*divisions/128*.5))
            clusters=[]
            for tick in ordered_ticks:
                if clusters and tick-clusters[-1][0]<=tolerance:
                    clusters[-1][1].extend(by_tick[tick])
                else:
                    clusters.append([tick,list(by_tick[tick])])
            timeline=[(tick,entries) for tick,entries in clusters]
        for _, entries in timeline:
            for _, _, note in entries:
                chord=note.find('chord')
                if chord is not None: note.remove(chord)
        onset_groups = defaultdict(list)
        active = defaultdict(list)
        for onset, entries in timeline:
            grouped = defaultdict(list)
            for staff,ticks,note in entries:
                event,label = rel[note]
                voice = int(label[0]) if model is not None else -1
                key = (staff,ticks,event['pitch']=='R',voice)
                grouped[key].append((staff,ticks,note,event,label))
            for key, group in grouped.items():
                staff,ticks,is_rest,slot = key
                if model is None:
                    lanes=active[staff]
                    voice=next((i for i,(end,_) in enumerate(lanes) if end<=onset),len(lanes))
                    if voice==len(lanes):lanes.append((0,None))
                    lanes[voice]=(onset+ticks,None)
                else:
                    voice=slot
                onset_groups[onset].append((staff,voice,ticks,group))
        cursor=0
        for onset, groups in sorted(onset_groups.items()):
            if cursor!=onset:
                kind='forward' if cursor<onset else 'backup'
                ET.SubElement(ET.SubElement(bar,kind),'duration').text=str(abs(cursor-onset))
            groups.sort(key=lambda item:(item[2],item[0],item[1]))
            for group_index,(staff,voice,ticks,group) in enumerate(groups):
                ordered_group=sorted(group,key=lambda row:(row[3]['pitch']=='R',-row[3]['y']))
                for index,(_,_,note,event,label) in enumerate(ordered_group):
                    if index:
                        note.insert(int(note.find('grace') is not None),ET.Element('chord'))
                    if ticks and note.find('duration') is not None:
                        note.find('duration').text=str(ticks)
                    voice_tag=ET.Element('voice');voice_tag.text=str(1+4*(staff-1)+voice)
                    note.insert(list(note).index(note.find('type')),voice_tag)
                    ET.SubElement(note,'staff').text=str(staff)
                    if notation and model is not None and label is not None and label[2] and event['pitch']!='R' and event['attributes'][1]<6:
                        ET.SubElement(note,'stem').text=('up','down')[int(label[2])-1]
                    bar.append(note)
                cursor=onset+ticks
                if group_index<len(groups)-1 and ticks:
                    ET.SubElement(ET.SubElement(bar,'backup'),'duration').text=str(ticks)
                    cursor=onset
            longest=max((item[2] for item in groups),default=0)
            cursor=onset+longest
            if notation and model is not None:
                for staff,voice,ticks,group in groups:
                    if not ticks: continue
                    levels=[0]
                    sounding=[item for item in group if item[3]['pitch']!='R']
                    for left,right in zip(sounding,sounding[1:]):
                        a,b=left[4],right[4]
                        levels.append(max(0,min(int(a[4]),int(b[3]),4-left[3]['attributes'][1],4-right[3]['attributes'][1])))
                    levels.append(0)
                    for idx,item in enumerate(sounding):
                        before,after=levels[idx:idx+2]
                        for level in range(1,max(before,after)+1):
                            status='begin' if level>before else 'end' if level>after else 'continue'
                            ET.SubElement(item[2],'beam',number=str(level)).text=status
    return ET.ElementTree(root)

def load_head(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = readout(state['width'])
    model.load_state_dict(state['weights'])
    return model.eval()







