"""Prepare location-assisted MSU-Bench diagnostics. No model calls. Python 3.10+."""
from pathlib import Path
import argparse,csv,hashlib,json,re,shutil,urllib.request
from collections import Counter
import pymupdf as fitz
import pyarrow.parquet as pq
from layout import systems,choose
ROOT=Path(__file__).resolve().parent
REV="46a26a8628ecfa8e8d5693992cee205cbf48da48"
PATTERN=re.compile(r'In measure (\d+), what is the ((?:highest|lowest) pitch|(?:longest|shortest) (?:note|rest) value)\?')
JOINT=re.compile(r'In measure (\d+), which note has the longest duration\?')
def classify(level,q):
    if level!=2:return
    m=PATTERN.fullmatch(q)
    if m:return int(m[1]),m[2].split()[1]
    m=JOINT.fullmatch(q)
    if m:return int(m[1]),'joint'
def normalize(ans,task):
    if task=='pitch':
        m=re.fullmatch(r'([A-G])([♯♭]?)(-?\d+)',ans.strip())
        if not m:return None
        return str(12*(1+int(m[3]))+dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[m[1]]+{'♭':-1,'♯':1,'':0}[m[2]])
    if task not in ('note','rest'):return None
    x=ans.lower().strip()
    if not x.endswith(' '+task):return None
    return {'whole':'4','half':'2','quarter':'1','eighth':'1/2','sixteenth':'1/4','thirty-second':'1/8','dotted eighth':'3/4'}.get(x.rsplit(' ',1)[0])
def fetch(data):
    wanted=json.loads((ROOT/'files.json').read_text())
    for rel,sha in wanted.items():
        dst=data/rel
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            url=f'https://huggingface.co/datasets/Krinos/MSU-Bench/resolve/{REV}/{rel}'
            print('Downloading',rel,flush=True)
            tmp=dst.with_suffix('.part')
            with urllib.request.urlopen(url,timeout=180) as r,tmp.open('wb') as f:
                shutil.copyfileobj(r,f)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=sha:raise ValueError('Unexpected download: '+rel)
            tmp.replace(dst)
        if hashlib.sha256(dst.read_bytes()).hexdigest()!=sha:raise ValueError('SHA-256 mismatch: '+rel)
    return sorted(data/rel for rel in wanted)
def geometric_index(doc):
    rows=[]
    for j,p in enumerate(doc,1):
        for i,r in enumerate(systems(p),1):
            rows.append(dict(**r,page=j,sys=i,w=p.rect.width,h=p.rect.height))
    return rows
def jsonl(path,rs):
    with path.open('w',encoding='utf-8') as w:
        for r in rs:w.write(json.dumps(r,ensure_ascii=False)+'\n')
def writecsv(path,rs):
    with path.open('w',encoding='utf-8-sig',newline='') as w:
        c=csv.DictWriter(w,fieldnames=list(rs[0]))
        c.writeheader();c.writerows(rs)
def crop(doc,z,out,key):
    # Export a full staff, retaining its header, and the corresponding entire system.
    page=doc[z['page']-1]
    x=z['x']; o=z['offset']
    ss=z['staff']
    def render(rect,factor,name):
        pix=page.get_pixmap(matrix=fitz.Matrix(factor,factor),clip=rect,colorspace=fitz.csGRAY,alpha=False)
        pix.save(str(out/'images'/(name+'.png')))
        return [round(x[o]*factor-pix.x,3),round(x[o+1]*factor-pix.x,3)]
    win=[]
    for j,(y,g) in enumerate(ss,1):
        rect=fitz.Rect(x[0]-g,y-6*g,x[-1]+g,y+10*g)
        win.append(render(rect,8/g,key+f'_staff{j:02d}'))
    top,g0=ss[0]; bottom,g1=ss[-1]
    grand=render(fitz.Rect(x[0]-g0,top-6*g0,x[-1]+g0,bottom+10*g1),8/g0,key+'_system')
    return dict(staff_x=win,system_x=grand)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('data'));ap.add_argument('--out',type=Path,default=Path('work'))
    ap.add_argument('--redetect',action='store_true',help='Rebuild all proposals from PDF layout')
    ap.add_argument('--index',type=Path,default=ROOT/'regions.json')
    args=ap.parse_args();out=args.out
    (out/'images').mkdir(parents=True,exist_ok=True)
    files=fetch(args.data)
    flat=pq.read_table(files[0]).to_pylist()
    idx={} if args.redetect else json.loads(args.index.read_text(encoding='utf8'))
    stats=Counter();manifest=[];gold={};inputs=[];qrows=[];regions={};done={};by_task=Counter()
    count=0
    for f in files[1:]:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=2):
            for d in batch.to_pylist():
                stats['scores']+=1
                doc=fitz.open(stream=d['pdf'],filetype='pdf')
                assert len(doc)==len(d['images'])
                stats['pages']+=len(doc)
                qs=d['questions']; assert Counter(qs['level'])=={1:3,2:3,3:3,4:3}
                ss=None
                for lev,q,a in zip(qs['level'],qs['question'],qs['answer'],strict=True):
                    count+=1; row=flat[count-1]
                    assert (d['song_id'],d['abc_notation'],lev,q,a)==tuple(row[k] for k in ['song_id','abc_notation','level','question','answer'])
                    stats['level_'+str(lev)]+=1
                    restricted=classify(lev,q)
                    if not restricted:continue
                    m,task=restricted
                    key=f"s{stats['scores']:03d}_m{m:03d}"
                    uid=f"q{count:04d}"
                    if key not in regions:
                        if args.redetect:
                            if ss is None:ss=geometric_index(doc)
                            regions[key]=choose(ss,m)
                        else:regions[key]=idx[key]
                    z=regions[key];std=normalize(a,task)
                    status='diagnostic' if task=='joint' else ('review_label' if std is None else ('unlocated' if not z else 'candidate'))
                    new_key=z and key not in done
                    if z:
                        if key not in done:
                            done[key]=crop(doc,z,out,key)
                            inputs.append(dict(region=key,page=z['page'],system=z['sys'],staves=len(z['staff']),**done[key]))
                    res=dict(id=uid,song_id=d['song_id'],region=key,level=lev,measure=m,task=task,status=status,
                        page=z['page'] if z else '',system=z['sys'] if z else '',staves=len(z['staff']) if z else '',
                        bar_in_system=z['offset']+1 if z else '',method=z['status'] if z else '',question=q)
                    manifest.append(res)
                    gold[uid]={'raw':a,'normalized':std}
                    if status=='candidate':
                        qrows.append(dict(id=uid,region=key,question=q))
                        by_task[task]+=1
                    if new_key:
                        # Highlighting is restricted to a separate review image.
                        pg=doc[z['page']-1]; x=z['x']; off=z['offset']
                        top,g=z['staff'][0];bottom,g2=z['staff'][-1]
                        pg.draw_rect(fitz.Rect(x[off],top-1.5*g,x[off+1],bottom+5.5*g2),color=(1,0,0),width=1.2)
                        pg.get_pixmap(matrix=fitz.Matrix(1.65,1.65)).save(str(out/'images'/(key+'_check.png')))
                        doc.close();doc=fitz.open(stream=d['pdf'],filetype='pdf')
                doc.close()
    assert count==len(flat)==1800 and stats['scores']==150
    writecsv(out/'audit.csv',manifest)
    active={r["region"] for r in qrows}
    jsonl(out/'regions_for_inference.jsonl',[r for r in inputs if r["region"] in active])
    jsonl(out/'questions.jsonl',qrows)
    (out/'regions.json').write_text(json.dumps(regions,indent=1))
    (out/'gold_private.json').write_text(json.dumps(gold,ensure_ascii=False,indent=1),encoding='utf8')
    cs=[r for r in manifest if r['status']=='candidate']
    summary=dict(stats=stats,counts=Counter(r['status'] for r in manifest),tasks=by_task,
                 candidate_scores=len({r['song_id'] for r in cs}),candidate_measures=len({r['region'] for r in cs}),
                 candidate_staves=Counter(r['staves'] for r in cs),layout=Counter(r['method'] for r in cs))
    (out/'audit.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
