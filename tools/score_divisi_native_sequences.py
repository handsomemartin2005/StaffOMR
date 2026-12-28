"""Supplementary native-format SER with the archived sequence training conventions.

No LMX conversion of hypotheses. Score all outputs, including caps and extra
staves. Koželuh page references have five explicit system breaks. Align the
six raster strips by their original vertical indices before serialization.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from xml.etree import ElementTree as ET
from pathlib import Path
import re,sys
from rapidfuzz.distance.Levenshtein import distance
from report_divisi_targets import O,R,M,SAVE,EXT,OL,KO,DO,load,sha,save,put,row,LABEL
sys.path.insert(0,str(EXT))
from metrics import kern_events,krn,xml_events,keys
VOC=O/'acl_smt_tromr_01a2b129/official/tromr/workspace/tokenizers'
rhythm,pitch,lift=[load(VOC/f'tokenizer_{k}.json')['model']['vocab'] for k in ['rhythm','pitch','lift']]
dest=SAVE/'native'
dest.mkdir(exist_ok=True)

def as_kern(measures,div):
    lines=['**kern\t**kern']
    for m in measures:
        slots=defaultdict(lambda:[[],[]])
        pos=0
        for e in m:
            if e.find('divisions') is not None:div=int(e.findtext('divisions'))
            d=int(e.findtext('duration',0))
            if e.tag=='backup':pos-=d
            if e.tag=='forward':pos+=d
            if e.tag!='note':continue
            if e.find('chord') is None:on=pos;pos+=d
            if e.get('print-object')=='no':continue
            p=e.find('pitch');s='r'
            if p is not None:
                o=int(p.findtext('octave'));a=int(p.findtext('alter','0'));n=p.findtext('step')
                s=(n.lower()*(o-3) if o>=4 else n*(4-o))+'#'*a+'-'*(-a)
            v=F(4*div,d) if d else None
            dur='8q' if not v else str(v.numerator)+('%'+str(v.denominator) if v.denominator>1 else '')
            staff=int(e.findtext('staff','1'))
            assert 1<=staff<=2
            slots[on][2-staff].append(dur+s)
        lines+=['\t'.join(' '.join(c) or '.' for c in slots[t]) for t in sorted(slots)]+['=\t=']
    return '\n'.join(lines+['*-\t*-']),div

def tr_tokens(measures,staff):
    seq=[]
    def other(s):
        if s in rhythm:seq.append((s,'nonote','nonote'))
    for m in measures:
        items=[];pos=0;on=0
        for el in m:
            d=int(el.findtext('duration',0))
            if el.tag=='attributes':
                for c in el.findall('clef'):
                    if int(c.get('number',1))==staff:other('clef-'+c.findtext('sign')+c.findtext('line'))
                if el.find('key') is not None:other('keySignature-'+keys[7+int(el.findtext('key/fifths'))]+'M')
                if el.find('time') is not None:other('timeSignature-'+el.findtext('time/beats')+'/'+el.findtext('time/beat-type'))
            if el.tag=='backup':pos-=d
            if el.tag=='forward':pos+=d
            if el.tag!='note':continue
            if el.find('chord') is None:on=pos;pos+=d
            if int(el.findtext('staff','1'))!=staff or el.get('print-object')=='no':continue
            typ=el.findtext('type','whole')
            val={'16th':'sixteenth','32nd':'thirty_second','64th':'sixty_fourth'}.get(typ,typ)+'.'*min(1,len(el.findall('dot')))
            p=el.find('pitch')
            if p is None:part=('rest-'+val,'nonote','nonote');rank=-1
            else:
                n='note-'+p.findtext('step')+p.findtext('octave')
                acc={'natural':'N','sharp':'#','flat':'b','flat-flat':'bb','double-sharp':'##'}.get(el.findtext('accidental'),'null')
                part=('note-'+val,n,'lift_'+acc);rank=pitch[n]
            items.append((on,rank,part))
        prev=None
        for on,_,part in sorted(items):
            if on==prev:other('|')
            seq.append(part);prev=on
        other('barline')
    return seq

def reference(rs):
    path=R/rs[0]['reference']
    assert {r['reference_sha256'] for r in rs}=={sha(path)}
    root=ET.parse(path).getroot()
    systems=[[]]
    for m in root.iter('measure'):
        if systems[-1] and m.find("print[@new-system='yes']") is not None:systems.append([])
        systems[-1].append(m)
    assert len(systems)==len(rs),(path,len(rs),len(systems))
    total=Counter()
    div=int(root.findtext('.//divisions'))
    for r,measures in zip(rs,systems):
        s,div=as_kern(measures,div)
        total.update(kern_events(krn(s))[0])
        smt=s.replace(' ',' <s> ').replace('\t',' <t> ').replace('\n',' <b> ').split()
        tr=[tr_tokens(measures,j) for j in (1,2)]
        assert sum(t[0].startswith(('note-','rest-')) for staff in tr for t in staff)==sum(n.get('print-object')!='no' for m in measures for n in m.findall('note'))
        yield r,smt,tr
    assert total==xml_events(root)[0],path

def tr_pred(item):
    t=[]
    for tok in item['tokens']:
        if tok[0]=='[EOS]':break
        if not t and tok[0]=='[BOS]':continue
        t.append(tuple(tok))
    return t

def score_domain(ds):
    base=EXT if ds==OL else O/('divisi_external_'+ds)
    fixed=load(base/'manifest.json')
    full=load(base/'full.json') if ds==OL else fixed
    assert len(full)=={OL:1493,DO:10,KO:60}[ds]
    by_id={r['id']:r for r in full}
    assert all(by_id[r['id']]['image_sha256']==r['image_sha256'] for r in fixed)
    assert Counter((r['image_sha256'],r['reference_sha256']) for r in fixed)==Counter((M['rows'][i]['image_sha256'],M['rows'][i]['reference_sha256']) for i in M['tests'][ds])
    groups=defaultdict(list)
    for r in full:groups[r['page'] if ds==KO else r['id']].append(r)
    vocab=load(base/'smt_config.json')['w2i']
    scores={a:{} for a in ['SMT','SMT5','TrOMR','TrOMR5']}
    for group in groups.values():
        group.sort(key=lambda r:r['image'])
        if ds==KO:assert [r['image'].split('_s')[-1] for r in group]==[f'{i}.png' for i in range(6)]
        for r,smt,tr in reference(group):
            i=r['id']
            for a,data in scores.items():
                p=base/'raw'/a/(i+'.json')
                raw=load(p)
                hashes=[sha(p)]
                if a.startswith('SMT'):
                    s=p.with_suffix('.txt')
                    text=s.read_text(encoding='utf8')
                    pred=re.findall(r'<[^>]*>|[^<]+',text)
                    assert ''.join(pred)==text and len(pred)==raw['tokens'] and all(t in vocab for t in pred)
                    edit=distance(pred,smt);n=len(smt);caps=int(raw['truncated'])
                    count=len(pred);extra=0;hashes.append(sha(s))
                else:
                    staff=[tr_pred(z) for z in raw]
                    from itertools import zip_longest
                    edit=sum(distance(x,y) for x,y in zip_longest(staff,tr,fillvalue=[]))
                    n=sum(map(len,tr));count=sum(map(len,staff));extra=max(len(staff)-2,0)
                    caps=sum(int(z['truncated']) for z in raw)
                data[i]=dict(edit=edit,tokens=n,hypothesis=count,caps=caps,extra=extra,hashes=hashes,reference=r['reference_sha256'])
    save(dest/(ds+'.json'),dict(driver=sha(Path(__file__)),predictions=scores))
    result={}
    for panel,group in [('fixed',fixed)]+([('full',full)] if ds==OL else []):
        result[panel]={}
        for a,data in scores.items():
            t={key:sum(data[r['id']][key] for r in group) for key in ['tokens','edit','hypothesis','caps','extra']}
            t['ser']=100*t['edit']/t['tokens']
            result[panel][a]=t
            print(ds,panel,a,round(t['ser'],3),t['edit'],t['tokens'],t['caps'],t['extra'],flush=True)
    return result

def run():
    train=load(EXT/'train.json')
    for r in train:
        root=ET.parse(R/r['reference']).getroot()
        s,_=as_kern(list(root.iter('measure')),int(root.findtext('.//divisions')))
        assert s==(EXT/'labels'/(r['id']+'.simple')).read_text()
    results={d:score_domain(d) for d in [OL,DO,KO]}
    save(SAVE/'native_ser.json',results)
    body=[]
    for d,data in results.items():
        for p,metrics in data.items():
            name=LABEL[d]+(' (407)' if p=='full' else ' (10)')
            body.append(row([name,*[metrics[a]['ser'] for a in ['SMT','SMT5','TrOMR','TrOMR5']]]))
    put('app_native_ser.tex',r'\midrule',r'\bottomrule','\n'.join(body))
if __name__=='__main__':run()
