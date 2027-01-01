"""Convert common OMR event JSONL to rule answers and answer-free LLM prompts. Offline."""
from pathlib import Path
import argparse,json,math
from fractions import Fraction
def read(p):
    with open(p,encoding='utf-8-sig') as f:return [json.loads(s) for s in f if s.strip()]
def write(p,rows):
    with open(p,'w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def unique(rows,key):
    d={r[key]:r for r in rows}
    if len(d)!=len(rows):raise ValueError('Duplicate '+key)
    return d
def events_in_bar(layout,raw,mode):
    # x is in the original crop, not in the resized model tensor.
    result=[]
    for e in raw:
        x=float(e['x'])
        k=e['staff'] if mode=='staff' else 1
        if type(k) is not int or not 1<=k<=layout['staves'] or not math.isfinite(x):raise ValueError(e)
        lo,hi=layout['staff_x'][k-1] if mode=='staff' else layout['system_x']
        pitch=e['pitch'];dur=Fraction(str(e['duration'])).limit_denominator(4096)
        if (pitch!='R' and (type(pitch) is not int or not 0<=pitch<=127)) or dur<0:raise ValueError(e)
        if lo<=x<hi:result.append((pitch,dur))
    return sorted(result,key=lambda e:(str(e[0]),e[1]))
def rule(q,events):
    # Only the six whitelisted question templates are supported.
    if 'pitch?' in q:
        nums=[p for p,t in events if p!='R']
        return str((max if 'highest' in q else min)(nums)) if nums else 'NA'
    if not ('rest value?' in q or 'note value?' in q):raise ValueError(q)
    vals=[d for p,d in events if (p=='R')==('rest value?' in q) and d>0]
    return str((max if 'longest' in q else min)(vals)) if vals else 'NA'
PROMPT="""The following unordered event list is for the measure asked about, across all staves. Each event is [MIDI pitch or R for rest, duration in quarter-note units]. Use only these events. For pitch questions answer with a MIDI integer. For durations use a reduced fraction or integer in quarter-note units, ignoring zero durations. Return only the number, or NA when the list lacks the requested evidence."""
def convert(work,event_file,mode,prefix):
    work=Path(work)
    layout=unique(read(work/'regions_for_inference.jsonl'),'region')
    outputs=unique(read(event_file),'region')
    if not set(outputs)<=set(layout):raise ValueError('Unknown region(s): '+str(set(outputs)-set(layout)))
    rows=[]; prompts=[]
    for q in read(work/'questions.jsonl'):
        key=q['region'];qid=q['id']
        if key not in outputs: continue
        e=events_in_bar(layout[key],outputs[key]['events'],mode)
        rows.append(dict(id=qid,answer=rule(q['question'],e)))
        prompts.append(dict(id=qid,prompt=PROMPT+'\nEvents: '+json.dumps([[p,str(t)] for p,t in e])+'\nQuestion: '+q['question']))
    write(str(prefix)+'.rule.jsonl',rows)
    write(str(prefix)+'.prompts.jsonl',prompts)
    print(len(rows),'questions processed. Missing answers will count as errors in scoring.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('events');p.add_argument('--work',default='work')
    p.add_argument('--mode',choices=['staff','system'],default='staff')
    p.add_argument('--prefix',default='pred')
    a=p.parse_args()
    convert(a.work,a.events,a.mode,a.prefix)
