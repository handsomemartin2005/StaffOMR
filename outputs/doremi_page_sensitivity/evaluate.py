from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'tools'))
from acl_cohorts import ROOT,O,D,DO,load,sha,save,validate,pixels
from check_works import signatures
import cv2,numpy as np,torch,acl_transfer as tr
from evaluate_eventnet_dual import with_memory,header_memory
from eventnet_dual_domains import build,source
from xml.etree import ElementTree as ET

def passages(row):
    grams=set()
    for part in ET.parse(ROOT/row['reference']).findall('part'):
        notes=[]
        for n in part.findall('measure/note'):
            if n.find('pitch') is not None and n.get('print-object')!='no':
                notes.append((n.findtext('pitch/step'),float(n.findtext('pitch/alter','0')),n.findtext('pitch/octave')))
        grams.update(tuple(notes[i:i+20]) for i in range(len(notes)-19))
    return grams

torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
B=O/'acl_budget_01a2b129'; plan=load(B/'plan.json')[DO];seed=plan['seed']
m=load(D/'manifest.json'); rows=m['rows']; fixed=m['tests'][DO];src=m['folds'][DO]['train']['480'];sup=sum(plan['groups'],[])
assert len(sup)==50 and len(src)==480 and sha(O/'ten_per_dataset/manifest.json')==m['frozen']
exclude=set(src+sup+fixed+m['folds'][DO]['val'])
blocked={rows[i][key] for i in exclude for key in ['image_sha256','pixels','reference_sha256']}
grams=set().union(*(passages(rows[i]) for i in sup+fixed))
sourcegrams=set().union(*(signatures(rows[i])[1] for i in src))
alt=fixed.copy();changes={}
for old in ['w17_p001','w19_p001']:
    pos=next(j for j,i in enumerate(fixed) if rows[i]['page']==old)
    candidates=sorted((v['page'],i) for i,v in rows.items() if i not in exclude and v['dataset']==DO and v['work']==rows[fixed[pos]]['work'] and v.get('cache'))
    for page,i in candidates:
        r=rows[i];validate(r)
        if any(r[key] in blocked for key in ['image_sha256','pixels','reference_sha256']):continue
        if passages(r)&grams or signatures(r)[1]&sourcegrams:continue
        assert pixels(ROOT/r['image'])==r['pixels'] and sha(ROOT/r['cache'])==r['cache_sha256']
        new='sensitivity_'+page;alt[pos]=new;changes[old]=page
        with np.load(ROOT/r['cache']) as f:
            arrays={k:f[k] for k in f.files if k.startswith('im')}
            assert arrays
            arrays.update({'labels'+k[2:]:np.empty((0,10)) for k in list(arrays)})
        dest=out/(new+'.npz');np.savez_compressed(dest,**arrays)
        rows[new]=dict(r,id=new,test=True,split='sensitivity',cache=dest.relative_to(ROOT).as_posix(),cache_sha256=sha(dest),origin=i)
        grams.update(passages(r));blocked.add(r['pixels']);break
    assert old in changes,old
assert len(set(alt)&set(fixed))==8 and len({rows[i]['pixels'] for i in alt})==10
meta=dict(design='Post hoc sensitivity only. Two original pages selected after inspecting errors. Earliest cached eligible same-work page, excluding all 50 supports, original panel, source and validation samples, duplicate content and 20-note overlap with supports or original panel.',changes=changes,frozen=m['frozen'],transfer=sha(D/'manifest.json'),fixed=fixed,alternate=alt,rows={i:rows[i] for i in sorted(set(fixed+alt))},support_excluded=sup)
print(changes,flush=True);save(out/'manifest.json',meta)
data=tr.Data();data.rows.update(meta['rows']);ids=list(dict.fromkeys(fixed+alt));data.prepare(ids)
memory=header_memory(data,src,ids,False);results={}
for k in [0,5,10]:
    base=(B if k else O/'acl_cross_01a2b129/matched')/DO/str(k)/'dual'
    r=load(base/'result.json');parent=source(DO,'dual',seed);info=load(parent/'result.json')
    assert r['support']==sup[:k] and r['seed']==seed and r['parent']==info['checkpoint'] and info['train']==src
    assert (r['bank']=='source' if k else r['views']==4 and r['vsm'])
    file=base/'adapt.pt' if k else parent/'selected.pt'
    assert sha(file)==(r['checkpoint'] if k else r['parent'])
    net=build('dual',seed);state=torch.load(file,weights_only=True,map_location='cpu');net.load_state_dict(state if k else state['model'])
    pred=with_memory(net,data,ids,memory,k==0)[-1];save(out/f'predictions_{k}.json',pred)
    row=dict(checkpoint=sha(file),support=r['support'],threshold=r['threshold'],views=1 if k else 4,bank='source')
    for name,panel in [('fixed',fixed),('alternate',alt)]:
        total,pages=tr.score(data.rows,{i:pred[i] for i in panel},data.gold,r['threshold']);assert len(pages)==10
        row[name]=dict(total=total,pages=pages);print(k,name,total,flush=True)
    row['archived']=r['results'][DO]['total'];results[str(k)]=row;save(out/'results.json',results)
    assert all(row['fixed']['total'][x]==row['archived'][x] for x in ['reference','matches','predicted'])
