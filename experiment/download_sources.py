"""Download and verify the exact public MVSA source archives used in this study.
No credentials are required for these Kaggle public-download endpoints. The script
does not redistribute tweets or images; users obtain them from the original source.
"""
from pathlib import Path
import argparse, hashlib, requests, time
SOURCES={
    'mvsa_single.zip':{
        'url':'https://www.kaggle.com/api/v1/datasets/download/vincemarcs/mvsasingle',
        'size':211155647,
        'sha256':'743963706a9d5722180ccfd156a165245a526d5f18a58a419ae867d5c5b69fc4'},
    'mvsa_multiple.zip':{
        'url':'https://www.kaggle.com/api/v1/datasets/download/vincemarcs/mvsamultiple',
        'size':945195530,
        'sha256':'1775dacfb8d2a71de6ff2a41f6631033c37fb52565aa383ebccc0b0406dfea7e'}}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',default='source_data');args=ap.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    for name,meta in SOURCES.items():
        path=out/name
        if path.exists() and path.stat().st_size==meta['size'] and digest(path)==meta['sha256']:
            print('verified existing',path,flush=True);continue
        start=time.time()
        with requests.get(meta['url'],stream=True,timeout=180) as r:
            r.raise_for_status()
            with path.open('wb') as f:
                for chunk in r.iter_content(4*1024*1024):
                    if chunk:f.write(chunk)
        got=digest(path)
        if path.stat().st_size!=meta['size'] or got!=meta['sha256']:
            path.unlink(missing_ok=True)
            raise RuntimeError(f'{name} failed integrity verification; expected {meta["sha256"]}, got {got}')
        print('verified',name,'seconds',time.time()-start,flush=True)
if __name__=='__main__':main()
