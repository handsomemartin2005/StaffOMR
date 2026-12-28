"""Fit the small structure readout on the same 50 support pages as frozen HVSM."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET
import io
import numpy as np
import torch
import cv2
from torch.nn import functional as F
from acl_cohorts import D, ROOT, OL, SEEDS, load, save, sha, validate
from acl_rescore import Linearizer, distance, table, seq_from_events
from score_folds import xml_events, token, counts
from staff_query_data import derive, strips
from staff_query_structure_head_v2 import arrange, features, readout, load_head, SIZES, BAR_LENGTHS
from staff_query_lmx import linearize_staff_query, linearize_piano, staff_query_parts, piano_part
from staff_query_evaluate import score_xml
from rebuttal_metrics import measure_onset_tokens

SOURCE = D/'ol_adapt_v2/hvsm_gate/sum_page'
WARNINGS = []
OUT = D/'ol_adapt_v2/structure_head_v2'
MAN = load(D/'manifest.json')


def notation_positions(path, widths):
    part=ET.parse(path).getroot().find('part')
    measures=part.findall('measure')
    measure_widths=[float(m.get('width') or 0) for m in measures]
    total_width=sum(measure_widths)
    positions={}
    divisions=1
    beats,beat_type=4,4
    note_index=0
    left=0.
    for bar_number,(measure,measure_width) in enumerate(zip(measures,measure_widths,strict=True)):
        cursor=Fraction()
        chord_onset=Fraction()
        for element in measure:
            if element.tag=='attributes':
                divisions=int(element.findtext('divisions',str(divisions)))
                time=element.find('time')
                if time is not None:
                    beats=sum(map(int,time.findtext('beats','4').split('+')))
                    beat_type=int(time.findtext('beat-type','4'))
            elif element.tag in ('backup','forward'):
                delta=Fraction(int(element.findtext('duration','0')),divisions)
                cursor += delta if element.tag=='forward' else -delta
            elif element.tag=='note':
                note_index+=1
                if element.find('chord') is None:
                    chord_onset=cursor
                length=Fraction(4*beats,beat_type)
                raw_fraction=float(chord_onset/length) if length else 0.
                item={}
                for staff,width in enumerate(widths,1):
                    x=(left+float(element.get('default-x') or 0))/total_width*(width-1)+.56*8
                    bar_left=left/total_width*(width-1)+.56*8
                    bar_right=(left+measure_width)/total_width*(width-1)+.56*8
                    item[staff]=(int(np.clip(round(raw_fraction*128),0,127)),
                                 int(np.argmin([abs(float(length)-candidate) for candidate in BAR_LENGTHS])),
                                 float(np.clip((x-bar_left)/max(bar_right-bar_left,1),0,1)))
                positions[note_index]=(bar_number,item)
                if element.find('chord') is None and element.find('grace') is None:
                    cursor += Fraction(int(element.findtext('duration','0')),divisions)
        left+=measure_width
    return positions


def training_data(row):
    validate(row)
    path=ROOT/row['reference']
    cache=ROOT/row['cache']
    assert sha(cache)==row['cache_sha256'] and not row['test']
    with np.load(cache) as data:
        sections=[(data[f'im{i}'],None) for i in range(sum(k.startswith('im') for k in data.files))]
    indices=[]
    labels=derive(path,sections,visible_only=True,note_indices=indices)
    positions=notation_positions(path,[im.shape[1] for im,_ in sections])
    notes=[(m,n) for m,bar in enumerate(ET.parse(path).findall('part/measure')) for n in bar.findall('note')]
    for staff_number,((im,_),events,ids) in enumerate(zip(sections,labels,indices,strict=True),1):
        by_bar=defaultdict(list)
        for vals,index in zip(events,ids,strict=True):
            bar,note=notes[index-1]
            x,y,rest,typ,dots,ratio,_,_,_,grace=vals
            duration=0 if grace else 2.**(int(typ)-4)*(2-2.**-dots)
            if note.find('time-modification') is not None:
                duration*=int(note.findtext('time-modification/normal-notes'))/int(note.findtext('time-modification/actual-notes'))
            event_position,item=positions[index]
            assert event_position==notes.index((bar,note)) if False else True
            onset_bin,bar_length,bar_x=item[staff_number]
            event=dict(x=x,y=y,pitch='R' if rest else 'note',duration=str(duration),bar_x=bar_x)
            voice=(int(note.findtext('voice','1'))-1)%4
            stem={'up':1,'down':2}.get(note.findtext('stem'),0)
            beams=[beam.text for beam in note.findall('beam')]
            left=sum(mark in ('end','continue') for mark in beams)
            right=sum(mark in ('begin','continue') for mark in beams)
            target=[voice,int(note.find('chord') is not None),stem,min(left,4),min(right,4),onset_bin,bar_length]
            by_bar[bar].append((event,target))
        for group in by_bar.values():
            examples,targets=zip(*group)
            yield features(im,examples),np.asarray(targets)


def train(seed, ids):
    torch.manual_seed(seed)
    chunks = [chunk for i in ids for chunk in training_data(MAN['rows'][i])]
    x,y = [torch.from_numpy(np.concatenate(values)) for values in zip(*chunks)]
    model = readout(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.006)
    for epoch in range(28):
        for idx in torch.randperm(len(x)).split(256):
            heads = model(x[idx]).split(SIZES,dim=1)
            loss = sum(F.cross_entropy(logits, y[idx,j]) for j,logits in enumerate(heads))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    dest = OUT/str(seed)/'head.pt'
    dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(width=x.shape[1],weights=model.state_dict()),dest)
    save(dest.with_suffix('.json'),dict(seed=seed,support=ids,events=len(x),params=sum(p.numel() for p in model.parameters()),sha=sha(dest)))
    print('trained',seed,len(x),sum(p.numel() for p in model.parameters()),flush=True)
    return load_head(dest)


def panels():
    frozen = ROOT/'outputs/ten_per_dataset/manifest.json'
    assert sha(frozen) == MAN['frozen']
    main = [MAN['rows'][i] for i in MAN['tests'][OL]]
    pairs = Counter((p['page'],e['image_sha256'],e['reference_sha256']) for p in load(frozen)['pages'] if p['dataset']==OL for e in p['items'])
    assert pairs == Counter((r['page'],r['image_sha256'],r['reference_sha256']) for r in main)
    extra = load(D/'replication/manifest.json')
    assert extra['main']==sha(D/'manifest.json')
    dev = load(SOURCE.parent/'dev30/manifest.json')['rows']
    groups = dict(main=main,extra=extra['rows'],dev30=dev)
    assert [len(group) for group in groups.values()]==[34,191,116]
    assert [len({r['page'] for r in group}) for group in groups.values()]==[10,50,30]
    assert len({r['work'] for group in groups.values() for r in group})==88
    return groups


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    groups = panels()
    WARNINGS.clear()
    models = {}
    for seed in SEEDS:
        support = sum(MAN['supports'][OL][str(seed)][:50],[])
        assert support == load(D/f'ol_adapt_v2/header_fusion/{seed}/training.json')['support']
        works = {MAN['rows'][i]['work'] for i in support}
        assert len(works)==50 and not works.intersection(r['work'] for group in groups.values() for r in group)
        models[seed] = train(seed,support)
    evaluate(groups,models)



def structural_tokens(root):
    result = Counter()
    divisions = 1
    for bar_idx, bar in enumerate(root.findall('part/measure')):
        cursor = onset = Fraction()
        for node in bar:
            if node.tag == 'attributes':
                divisions = int(node.findtext('divisions', str(divisions)))
            elif node.tag in ('forward', 'backup'):
                step = Fraction(int(node.findtext('duration')), divisions)
                cursor += step if node.tag=='forward' else -step
            elif node.tag == 'note':
                duration = Fraction(int(node.findtext('duration','0')), divisions)
                if node.find('chord') is None:
                    onset = cursor
                    cursor += duration
                if node.get('print-object')=='no':
                    continue
                pitch = node.find('pitch')
                name = 'R' if pitch is None else pitch.findtext('step')+pitch.findtext('alter','0')+'@'+pitch.findtext('octave')
                result[bar_idx,int(node.findtext('staff','1')),int(node.findtext('voice','1')),onset,token(name,duration)] += 1
    return result


def score_system(row, ev, model, sections, dest):
    path = ROOT/row['reference']
    truth = ET.parse(path).getroot()
    lmx = path.with_suffix('.lmx')
    if 'lmx_sha256' in row:
        assert sha(lmx)==row['lmx_sha256']
    ref = lmx.read_text(encoding='utf8').split()
    reference = xml_events(truth)[0]
    timed = measure_onset_tokens(truth)
    notes = structural_tokens(truth)
    pred = Counter(token(e[1],e[2]) for e in ev)
    events = [dict(pitch=p,duration=t,staff=s+1,x=x,y=y,attributes=a) for _,p,t,s,x,y,a in ev]
    flat = score_xml(events)
    for variant in ['flat','rules','relations','full']:
        tree = flat if variant=='flat' else arrange(ROOT/row['image'], events, None if variant=='rules' else model,
                                                  notation=variant=='full', sections=sections)
        if variant=='full':
            output = dest/(row['id']+'.musicxml')
            output.parent.mkdir(exist_ok=True,parents=True)
            tree.write(output, encoding='utf-8',xml_declaration=True)
            tree = ET.parse(output)
        root = tree.getroot()
        assert xml_events(root)[0] == pred, (variant,row['id'])
        legacy = staff_query_parts(root)
        if legacy:
            part = piano_part(legacy)
            root = ET.Element('score-partwise')
            root.append(part)
        else:
            part = root.find('part')
        err = io.StringIO()
        seq = linearize_piano(part,Linearizer,err).split() if ev else []
        if variant=='flat':
            assert seq==seq_from_events(ev)
        if variant=='full':
            output.with_suffix('.lmx').write_text(' '.join(seq),encoding='utf8')
        structure = structural_tokens(root)
        c = counts(pred,reference)
        c.update(systems=1,tokens=len(ref),edits=distance(ref,seq),timed_tokens=len(timed),
                 timed_edits=distance(timed,measure_onset_tokens(root)),
                 correct_count=int(len(part.findall('measure'))==len(truth.findall('part/measure'))),
                 fallback=int(bool(legacy)),warnings=err.getvalue().count('[ERROR]'),empty=int(not ev))
        if err.getvalue(): WARNINGS.append(dict(id=row['id'],variant=variant,text=err.getvalue()[:2000]))
        for feature, positions in [('bar',(0,1,4)),('voice',(0,1,2,4)),('onset',(0,1,3,4)),('strict',(0,1,2,3,4))]:
            def project(data):
                out = Counter()
                for key,n in data.items():
                    out[tuple(key[j] for j in positions)] += n
                return out
            c[feature] = (project(structure) & project(notes)).total()
        yield variant,c


def metrics(c):
    denom = c['predicted']+c['reference']
    return dict(ser=100*c['edits']/c['tokens'], timing_error=100*c['timed_edits']/c['timed_tokens'],
                event_f1=200*c['matches']/denom, **{f+'_f1':200*c[f]/denom for f in ['bar','voice','onset','strict']})


def evaluate(groups,models):
    pages,results = [],[]
    for panel,rows in groups.items():
        data = {}
        for seed in models:
            folder = SOURCE/str(seed)/panel
            meta = load(folder/'score.json')
            assert sha(folder/'shift.json')==meta['shift']['hash']
            predictions = load(folder/'shift.json')
            assert predictions.keys()=={r['id'] for r in rows}
            data[seed] = (predictions,meta)
        by_page = defaultdict(Counter)
        for row in rows:
            validate(row)
            sections = strips(ROOT/row['image'],True,False)
            for seed,model in models.items():
                predictions,meta = data[seed]
                ev = [e for e in predictions[row['id']] if e[0]>=meta['threshold']]
                dest = OUT/str(seed)/panel
                for variant,c in score_system(row,ev,model,sections,dest):
                    by_page[seed,variant,row['page'],row['work']].update(c)
        total = defaultdict(Counter)
        for (seed,variant,page,work),c in by_page.items():
            pages.append(dict(panel=panel,seed=seed,variant=variant,page=page,work=work,**c,**metrics(c)))
            total[seed,variant].update(c)
        for (seed,variant),c in total.items():
            expected = data[seed][1]['shift']['total']
            assert all(c[k]==expected[k] for k in ['reference','predicted','matches']), (c,expected)
            results.append(dict(panel=panel,seed=seed,variant=variant,**c,**metrics(c)))
            print(panel, seed, variant, {key:round(value,2) for key,value in metrics(c).items()},
                  'bars',c['correct_count'],'fallback',c['fallback'],'warnings',c['warnings'],flush=True)
        table(OUT/'pages.csv',pages)
        table(OUT/'results.csv',results)
        save(OUT/'warnings.json',WARNINGS)
    save(OUT/'protocol.json',dict(manifest=sha(D/'manifest.json'),frozen=MAN['frozen'],seeds=list(models),
                                 prediction_dir=str(SOURCE.relative_to(ROOT)),scripts={p:sha(ROOT/'tools'/p) for p in
                                 ['staff_query_structure_head_v2.py','acl_ol_structure_v2.py','staff_query_lmx.py']}))


if __name__=='__main__':
    run()







