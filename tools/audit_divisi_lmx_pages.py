"""Check the frozen page references once per page before any sequence scoring."""
from collections import defaultdict
import io,sys
from xml.etree import ElementTree as ET
from acl_cohorts import ROOT,O,D,sha,load,save,DO,KO
from score_folds import xml_events,lmx_to_xml,read
sys.path.insert(0,str(ROOT/'.local-tools/olimpic-icdar24'))
from app.linearization.Linearizer import Linearizer
OUT=O/'divisi_final_audit'
def check(ds):
    m=load(D/'manifest.json')
    assert m['frozen']==sha(O/'ten_per_dataset/manifest.json')
    groups=defaultdict(list)
    for i in m['tests'][ds]:
        groups[m['rows'][i]['page']].append(m['rows'][i])
    assert len(groups)==10
    records={}
    for page,rows in groups.items():
        rows.sort(key=lambda r:r['image'])
        p=ROOT/rows[0]['reference']
        assert {r['reference_sha256'] for r in rows}=={sha(p)}
        if ds==KO:assert [r['image'].split('_s')[-1] for r in rows]==[str(n)+'.png' for n in range(6)]
        gold=read(p)[0]
        root=ET.parse(p).getroot()
        info=dict(reference=sha(p),events=gold.total(),systems=[r['id'] for r in rows],valid=False)
        records[page]=info
        try:
            assert len(root.findall('part'))==1
            err=io.StringIO()
            writer=Linearizer(errout=err)
            writer.process_part(root.find('part'))
            tokens=writer.output_tokens
            decoded=lmx_to_xml(' '.join(tokens))
            back=xml_events(decoded)[0]
            info.update(native_missing=(gold-back).total(),native_extra=(back-gold).total())
            # A chord may contain G-natural and G-sharp at the same onset.
            # The upstream pitch alternator applies one accidental to both.
            # Verify the written signs directly on the decoded copy. Never
            # edit reference tokens, candidate tokens or the Event-F1 reader.
            num=0
            for n in decoded.iter('note'):
                pitch=n.find('pitch')
                sign=n.findtext('accidental')
                if pitch is None or sign not in ('natural','flat','sharp'): continue
                actual={'natural':0,'flat':-1,'sharp':1}[sign]
                if int(pitch.findtext('alter','0'))!=actual:
                    num+=1
                    if pitch.find('alter') is None:ET.SubElement(pitch,'alter')
                    pitch.find('alter').text=str(actual)
            back=xml_events(decoded)[0]
            info['explicit_signs_overriding_inference']=num
            info.update(missing=(gold-back).total(),extra=(back-gold).total(),valid=gold==back,
                        tokens=tokens,warnings=err.getvalue().splitlines())
        except Exception as exc:info['error']=repr(exc)
        print(page,info['valid'],info.get('error'),info.get('missing'),info.get('extra'))
    assert sum(x['events'] for x in records.values())=={DO:656,KO:4482}[ds]
    save(OUT/f'{ds}_reference_check.json',records)
if __name__=='__main__':
    for d in [DO,KO]:check(d)
