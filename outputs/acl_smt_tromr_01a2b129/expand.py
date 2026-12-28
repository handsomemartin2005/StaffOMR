from metrics import *
m=load(D.parent/'acl_transfer/manifest.json')
f=load(D/'manifest.json')
idx={r['image']:r for r in f}
s=load(D.parent/'acl_transfer/eventnet_dual/supplement/manifest.json')
assert s['source']==hashlib.sha256((D.parent/'acl_transfer/manifest.json').read_bytes()).hexdigest()
rows=[]
for j,r in enumerate(s['rows']):
 if r['panel']=='dev30':continue
 i=f'i{1000+j}'
 if r['panel']=='main':
  t=idx[r['image']];i=t['id']
  assert all(t[k]==r[k] for k in ['image_sha256','reference_sha256'])
 rows.append(dict(r,id=i,smoke=False,models=['SMT']))
assert len(rows)==len(set(r['id'] for r in rows))==1493 and len(set(r['page'] for r in rows))==407
assert len(set(r['id'] for r in rows)&{r['id'] for r in f})==34
sup=[m['rows'][i] for i in sum(m['supports']['OLiMPiC']['77142'][:5],[])]
assert len(sup)==14 and not set(r['work'] for r in sup)&set(r['work'] for r in rows)
for r in rows+sup:
 for k in ['image','reference']:assert hashlib.sha256((R/r[k]).read_bytes()).hexdigest()==r[k+'_sha256']
assert sum(read(R/r['reference'])[0].total() for r in rows)==95369
for name,entries in [('full',rows),('support',sup)]: (D/(name+'.json')).write_text(json.dumps(entries,indent=2))
print(len(rows),len(sup))
