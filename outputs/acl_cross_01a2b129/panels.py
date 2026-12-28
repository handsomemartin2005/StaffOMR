from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
from staff_query_data import locate
m=load(D/'manifest.json')
assert sha(O/'ten_per_dataset/manifest.json')==m['frozen']
panels={}
for d in [DO,KO,DE,MU,'FP-GrandStaff','Polish Scores']:
 if d in m['tests']:rows=[m['rows'][i] for i in m['tests'][d]]
 else:rows=[dict(p['items'][0],page=p['page'],id=p['page'],dataset=d) for p in load(O/'ten_per_dataset/manifest.json')['pages'] if p['dataset']==d]
 for r in rows:
  validate(r)
  gray=cv2.imread(str(ROOT/r['image']),0)
  cuts=[[0,len(gray)]]
  if d in [MU,'FP-GrandStaff','Polish Scores',DO]:
   if np.percentile(gray,75)<245:
    mean=cv2.GaussianBlur(gray,(0,0),8).astype(np.float32)
    ink=np.uint8(np.clip((mean-gray.astype(np.float32)-6)*3.6,0,255))
   else:ink=255-gray
   ll=locate(ink)
   if ll:
    cuts=[]
    for i in range(0,len(ll),2):
     j=min(i+1,len(ll)-1)
     top=max(0,int(ll[i][0]-1.5*(ll[i][4]-ll[i][0])),int((ll[i-1][4]+ll[i][0])/2) if i else 0)
     bot=min(len(gray),int(ll[j][4]+1.5*(ll[j][4]-ll[j][0])),int((ll[j][4]+ll[j+1][0])/2) if j+1<len(ll) else len(gray))
     assert top<bot
     cuts.append([top,bot])
  r['cuts']=cuts
 assert len({r['page'] for r in rows})==10
 panels[d]=rows
 print(d,len(rows),[len(r['cuts']) for r in rows])
save(X/'panels.json',panels)
