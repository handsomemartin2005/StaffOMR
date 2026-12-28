import urllib.request as u,json,base64,hashlib,pathlib,concurrent.futures
D=pathlib.Path(__file__).resolve().parent/'official'
rev='d1aa83a34fb4a05f33ceb4f917917b88600a9bc6'
api='https://api.github.com/repos/NetEase/Polyphonic-TrOMR/git/'
a=json.load(u.urlopen(api+'trees/'+rev+'?recursive=1',timeout=20))
def get(r):
 p=r['path']
 if r['type']!='blob' or not (p.startswith('tromr/') or p in ['requirements.txt','LICENSE']) or 'ipynb' in p:return
 f=D/p;f.parent.mkdir(parents=True,exist_ok=True)
 if f.exists():return
 for url in [r['url'],'https://raw.githubusercontent.com/NetEase/Polyphonic-TrOMR/'+rev+'/'+p,r['url']]:
  try:
   b=u.urlopen(u.Request(url,headers={'Accept':'application/vnd.github.raw+json'}),timeout=50).read()
   if len(b)!=r['size']:b=base64.b64decode(json.loads(b)['content'])
   assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['sha']
   f.write_bytes(b);print(p,len(b));return
  except Exception as e:print(p,str(e))
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(get,a['tree']))
