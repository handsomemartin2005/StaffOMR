"""Extract geometric proposals from MuseScore PDFs. No note or answer labels used."""
from collections import defaultdict
import re

def systems(page):
    h=defaultdict(set)
    v=[]
    for path in page.get_drawings():
        for seg in path['items']:
            if seg[0]!='l': continue
            _,a,b=seg
            if abs(a.y-b.y)<.03 and b.x-a.x>6:
                h[round(a.x,1),round(b.x,1)].add(round(a.y,2))
            if abs(a.x-b.x)<.06 and abs(b.y-a.y)>7:
                v.append((a.x,min(a.y,b.y),max(a.y,b.y)))
    st=defaultdict(list)
    for (l,r),ys in h.items():
        ys=sorted(ys)
        for i in range(len(ys)-4):
            top=ys[i]
            space=(ys[i+4]-top)/4
            if 1<space<14 and max(abs(top+j*space-ys[i+j]) for j in range(1,4))<.06:
                st[top].append((l,r,round(space,3)))
    rows=[]
    for y,z in sorted(st.items()):
        z=sorted(z)
        if sum(b-a for a,b,_ in z)<.32*page.rect.width: continue
        if rows and y-rows[-1][0]<rows[-1][1]*4.2: continue
        xs=[x[0] for x in z]+[z[-1][1]]
        rows.append([y,z[0][2],xs])
    nums=[(a,b,c,d,int(txt)) for a,b,c,d,txt,*_ in page.get_text('words') if re.fullmatch(r'[0-9]{1,3}',txt)]
    def label(y,g,x):
        n0=[(abs((a+c)/2-x[0])+abs(d-y+g),n) for a,b,c,d,n in nums
               if x[0]-6*g< (a+c)/2 < x[0]+2.4*g and -6*g<d-y<.6*g and n>0]
        return min(n0)[1] if n0 else None
    groups=[]
    for row in rows:
        t,g,x=row
        if groups:
            u=groups[-1][-1]
            linked=any(a<=u[0]+4.2*u[1] and b>=t-.2*g and abs(xx-x[0])<2*g for xx,a,b in v)
            common=(len(x)==len(u[2]) and all(abs(x1-x2)<.9*g for x1,x2 in zip(x,u[2])))
            if linked or (common and len(x)>2 and t-u[0]<20*g and not label(t,g,x)):
                groups[-1].append(row)
                continue
        groups.append([row])
    results=[]
    for group in groups:
        y,g,x=group[0]
        results.append(dict(x=x,staff=[[u[0],u[1]] for u in group],printed=label(y,g,x),
                          same=all(len(u[2])==len(x) for u in group)))
    return results


def choose(ss,m):
    starts=[]
    for i,s in enumerate(ss):
        n=s["printed"]
        if n is not None: pass
        elif i==0: n=1
        else: n=starts[-1]+len(ss[i-1]["x"])-1
        # A pickup can be written as unnumbered bar 0.
        if i==0 and not s["printed"] and len(ss)>1 and ss[1]["printed"]==len(s["x"])-1:
            n=0
        starts.append(n)
    matches=[i for i,s in enumerate(ss) if starts[i]<=m<starts[i]+len(s["x"])-1]
    if not matches: return None
    i=matches[0]; s=ss[i]
    if len(matches)>1:status='multiple'
    elif not s['same']:status='alignment'
    elif i==0 and starts[i]==0:status='pickup'
    elif (i+1<len(ss) and starts[i+1]-starts[i]!=len(s['x'])-1):status='next_check'
    elif s['printed'] is not None: status='printed'
    elif i==0 and len(ss)>1 and ss[1]['printed']:status='first'
    else:status='counted'
    return dict(**s,start=starts[i],offset=m-starts[i],status=status)
