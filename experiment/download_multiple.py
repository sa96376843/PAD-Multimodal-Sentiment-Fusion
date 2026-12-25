import requests,pathlib,hashlib,zipfile,time
u='https://www.kaggle.com/api/v1/datasets/download/vincemarcs/mvsamultiple'
p=pathlib.Path('/tmp/mvsa_multiple.zip')
with requests.get(u,stream=True,timeout=180) as r:
 r.raise_for_status(); total=int(r.headers.get('content-length',0)); done=0;t=time.time()
 with p.open('wb') as f:
  for chunk in r.iter_content(1024*1024):
   if chunk: f.write(chunk);done+=len(chunk)
   if done%(50*1024*1024)<1024*1024:print(done,total,time.time()-t,flush=True)
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
print('saved',p.stat().st_size,h.hexdigest(),flush=True)
out=pathlib.Path('/mnt/agents/work/data/mvsa_multiple_raw');out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(p) as z:z.extractall(out)
print('extracted',flush=True)
