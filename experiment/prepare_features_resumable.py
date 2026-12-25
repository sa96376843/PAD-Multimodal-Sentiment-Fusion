"""Resumable frozen-feature extraction; semantics match prepare_features.py.
Each small chunk is persisted immediately. No labels or cross-sample statistics are
used by the encoders. Chunked execution is only a recovery mechanism.
"""
from pathlib import Path
import argparse, html, json, re, time, zipfile, io, os
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from transformers import AutoTokenizer, AutoModel

ImageFile.LOAD_TRUNCATED_IMAGES=True
ap=argparse.ArgumentParser()
ap.add_argument('--dataset',choices=['single','multiple'],default='multiple')
ap.add_argument('--mode',choices=['text','image','all'],default='all')
ap.add_argument('--max-chunks',type=int,default=0,help='0 means all remaining chunks')
ap.add_argument('--archive',default='',help='Optional source ZIP; avoids extracting raw tweet/image files')
ap.add_argument('--fixed-through-chunk',type=int,default=-1,help='Use fixed length 96 through this zero-based chunk; use 8 to reproduce the recorded Multiple recovery')
args=ap.parse_args()
ARCHIVE=zipfile.ZipFile(args.archive) if args.archive else None
PREFIX='MVSA/data/' if args.dataset=='multiple' else 'MVSA_Single/data/'
ROOT=Path(os.environ.get('MVSA_WORK','/mnt/agents/work'))
DATA=ROOT/('data/mvsa_single_raw/MVSA_Single/data' if args.dataset=='single' else 'data/mvsa_multiple_raw/MVSA/data')
PROTO=ROOT/f'fair_repo/fair_multimodal_sentiment-main/data/mvsa_{args.dataset}'
OUT=ROOT/('experiment/features' if args.dataset=='single' else 'experiment/features_multiple')
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
pairs=pd.read_csv(PROTO/'valid_pairlist.txt',header=None,names=['id','y','yt','yi'])
ids=pairs.id.astype(int).tolist()

def clean_tweet(s):
    s=html.unescape(s);s=re.sub(r'https?://\S+|www\.\S+','<url>',s)
    s=re.sub(r'@[A-Za-z0-9_]+','<user>',s);return re.sub(r'\s+',' ',s).strip()
def read_text(i):
    if ARCHIVE is not None:return ARCHIVE.read(f'{PREFIX}{i}.txt').decode('utf-8',errors='ignore')
    return (DATA/f'{i}.txt').read_text(encoding='utf-8',errors='ignore')
texts=[clean_tweet(read_text(i)) for i in ids]

class TweetData(Dataset):
    def __init__(self,ids,texts,tok):self.ids=ids;self.texts=texts;self.tok=tok
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):return self.texts[i]

def finish_chunks(chunk_dir,target,encoder):
    files=sorted(chunk_dir.glob('chunk_*.npz'))
    chunks=[np.load(p) for p in files]
    got_ids=np.concatenate([z['ids'] for z in chunks]);x=np.concatenate([z['x'] for z in chunks]).astype(np.float32)
    if len(got_ids)!=len(ids) or set(got_ids.tolist())!=set(ids):
        print('Incomplete chunks',len(got_ids),'of',len(ids),flush=True);return False
    pos={v:i for i,v in enumerate(got_ids.tolist())};order=np.array([pos[i] for i in ids])
    x=x[order];assert np.array_equal(got_ids[order],np.array(ids))
    tmp=target.with_suffix('.tmp.npz');np.savez(tmp,ids=np.array(ids),x=x,encoder=encoder)
    # Validate the assembled container before exposing it to the training pipeline.
    check=np.load(tmp);assert np.array_equal(check['ids'],np.array(ids)) and np.isfinite(check['x']).all()
    tmp.replace(target)
    print('FINAL',target,x.shape,flush=True);return True

def extract_text():
    target=OUT/'text_features.npz'
    if target.exists():print('Text features already exist',flush=True);return
    name='cardiffnlp/twitter-roberta-base-sentiment-latest'
    revision='3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7'
    tok=AutoTokenizer.from_pretrained(name,revision=revision);model=AutoModel.from_pretrained(name,revision=revision);model.eval()
    chunk_dir=OUT/'text_chunks';chunk_dir.mkdir(exist_ok=True)
    chunk_size=240;ranges=[(s,min(s+chunk_size,len(ids))) for s in range(0,len(ids),chunk_size)]
    remaining=[(k,s,e) for k,(s,e) in enumerate(ranges) if not (chunk_dir/f'chunk_{k:04d}.npz').exists()]
    if args.max_chunks:remaining=remaining[:args.max_chunks]
    start=time.time()
    for k,s,e in remaining:
        padding='max_length' if k<=args.fixed_through_chunk else True
        loader=DataLoader(TweetData(ids[s:e],texts[s:e],tok),batch_size=24,shuffle=False,num_workers=0,
            collate_fn=lambda batch:tok(batch,truncation=True,max_length=96,padding=padding,return_tensors='pt'))
        feats=[]
        with torch.no_grad():
            for batch in loader:
                input_ids,mask=batch['input_ids'],batch['attention_mask']
                hidden=model(input_ids=input_ids,attention_mask=mask).last_hidden_state
                cls=hidden[:,0,:];mean=(hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
                feats.append(torch.cat([cls,mean],1).numpy())
        x=np.concatenate(feats).astype(np.float32);tmp=chunk_dir/f'chunk_{k:04d}.tmp.npz'
        np.savez_compressed(tmp,ids=np.array(ids[s:e]),x=x);tmp.replace(chunk_dir/f'chunk_{k:04d}.npz')
        print(f'text chunk {k+1}/{len(ranges)} samples={s}:{e} elapsed={time.time()-start:.1f}s',flush=True)
    finish_chunks(chunk_dir,target,name)

class ImageData(Dataset):
    def __init__(self,ids):
        self.ids=ids;self.tf=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        sample=self.ids[i]
        try:
            if ARCHIVE is not None:
                with Image.open(io.BytesIO(ARCHIVE.read(f'{PREFIX}{sample}.jpg'))) as im:x=self.tf(im.convert('RGB'))
            else:
                with Image.open(DATA/f'{sample}.jpg') as im:x=self.tf(im.convert('RGB'))
        except Exception as e:print('image error',sample,e,flush=True);x=torch.zeros(3,224,224)
        return x,sample

def extract_image():
    target=OUT/'image_features.npz'
    if target.exists():print('Image features already exist',flush=True);return
    name='torchvision.resnet18.IMAGENET1K_V1';weights=models.ResNet18_Weights.IMAGENET1K_V1
    model=models.resnet18(weights=weights);model.fc=torch.nn.Identity();model.eval()
    chunk_dir=OUT/'image_chunks';chunk_dir.mkdir(exist_ok=True)
    chunk_size=480;ranges=[(s,min(s+chunk_size,len(ids))) for s in range(0,len(ids),chunk_size)]
    remaining=[(k,s,e) for k,(s,e) in enumerate(ranges) if not (chunk_dir/f'chunk_{k:04d}.npz').exists()]
    if args.max_chunks:remaining=remaining[:args.max_chunks]
    start=time.time()
    for k,s,e in remaining:
        loader=DataLoader(ImageData(ids[s:e]),batch_size=48,shuffle=False,num_workers=0)
        feats=[];got=[]
        with torch.no_grad():
            for xb,ib in loader:feats.append(model(xb).numpy());got.extend(ib.numpy().tolist())
        x=np.concatenate(feats).astype(np.float32);tmp=chunk_dir/f'chunk_{k:04d}.tmp.npz'
        np.savez_compressed(tmp,ids=np.array(got),x=x);tmp.replace(chunk_dir/f'chunk_{k:04d}.npz')
        print(f'image chunk {k+1}/{len(ranges)} samples={s}:{e} elapsed={time.time()-start:.1f}s',flush=True)
    finish_chunks(chunk_dir,target,name)

if __name__=='__main__':
    print('samples',len(ids),'empty_texts',sum(not t for t in texts),flush=True)
    if args.mode in ['text','all']:extract_text()
    if args.mode in ['image','all']:extract_image()
    print('invocation complete',flush=True)
