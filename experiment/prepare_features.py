"""Extract frozen text and image features for the valid MVSA-Single protocol.
No test labels are used in feature extraction. Encoders are frozen.
"""
from pathlib import Path
import os, re, html, json, time, argparse
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from transformers import AutoTokenizer, AutoModel

ImageFile.LOAD_TRUNCATED_IMAGES = True
parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=['single','multiple'],default='single');args=parser.parse_args()
ROOT = Path(os.environ.get('MVSA_WORK','/mnt/agents/work'))
DATA = ROOT/('data/mvsa_single_raw/MVSA_Single/data' if args.dataset=='single' else 'data/mvsa_multiple_raw/MVSA/data')
PROTO = ROOT/f'fair_repo/fair_multimodal_sentiment-main/data/mvsa_{args.dataset}'
OUT = ROOT/('experiment/features' if args.dataset=='single' else 'experiment/features_multiple')
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)

pairs = pd.read_csv(PROTO/'valid_pairlist.txt', header=None, names=['id','y','yt','yi'])
ids = pairs.id.astype(int).tolist()

def clean_tweet(s):
    s = html.unescape(s)
    s = re.sub(r'https?://\S+|www\.\S+', '<url>', s)
    s = re.sub(r'@[A-Za-z0-9_]+', '<user>', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

texts=[]
for i in ids:
    p=DATA/f'{i}.txt'
    texts.append(clean_tweet(p.read_text(encoding='utf-8',errors='ignore')))

# Save an auditable manifest before running any model.
manifest = pairs.copy()
manifest['text'] = texts
manifest['text_chars'] = manifest.text.str.len()
manifest.to_csv(OUT/'manifest.csv', index=False)

class TweetData(Dataset):
    def __init__(self, ids, texts, tokenizer, max_len=96):
        self.ids=ids; self.texts=texts; self.tokenizer=tokenizer; self.max_len=max_len
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        z=self.tokenizer(self.texts[idx], truncation=True, max_length=self.max_len,
                         padding='max_length', return_tensors='pt')
        return z['input_ids'].squeeze(0), z['attention_mask'].squeeze(0)

def extract_text():
    target=OUT/'text_features.npz'
    if target.exists():
        print('Text features already exist', flush=True); return
    name='cardiffnlp/twitter-roberta-base-sentiment-latest'
    revision='3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7'
    tok=AutoTokenizer.from_pretrained(name,revision=revision)
    model=AutoModel.from_pretrained(name,revision=revision)
    model.eval()
    loader=DataLoader(TweetData(ids,texts,tok),batch_size=24,shuffle=False,num_workers=0)
    feats=[]; start=time.time()
    with torch.no_grad():
        for n,(input_ids,mask) in enumerate(loader):
            out=model(input_ids=input_ids,attention_mask=mask)
            # CLS plus mean pooling provides complementary global and token-level information.
            hidden=out.last_hidden_state
            cls=hidden[:,0,:]
            mean=(hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            feats.append(torch.cat([cls,mean],dim=1).numpy())
            if n%20==0: print(f'text batch {n+1}/{len(loader)} elapsed={time.time()-start:.1f}s',flush=True)
    x=np.concatenate(feats).astype(np.float32)
    np.savez_compressed(target, ids=np.array(ids), x=x, encoder=name)
    print('text features',x.shape,'seconds',time.time()-start,flush=True)

class ImageData(Dataset):
    def __init__(self, ids):
        self.ids=ids
        self.tf=transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])])
    def __len__(self): return len(self.ids)
    def __getitem__(self,idx):
        i=self.ids[idx]
        try:
            with Image.open(DATA/f'{i}.jpg') as im: im=im.convert('RGB'); x=self.tf(im)
        except Exception as e:
            print('image error',i,e,flush=True); x=torch.zeros(3,224,224)
        return x,i

def extract_image():
    target=OUT/'image_features.npz'
    if target.exists():
        print('Image features already exist',flush=True); return
    weights=models.ResNet18_Weights.IMAGENET1K_V1
    model=models.resnet18(weights=weights)
    model.fc=torch.nn.Identity(); model.eval()
    loader=DataLoader(ImageData(ids),batch_size=48,shuffle=False,num_workers=0)
    feats=[]; got_ids=[]; start=time.time()
    with torch.no_grad():
        for n,(xb,ib) in enumerate(loader):
            feats.append(model(xb).numpy()); got_ids.extend(ib.numpy().tolist())
            if n%10==0: print(f'image batch {n+1}/{len(loader)} elapsed={time.time()-start:.1f}s',flush=True)
    x=np.concatenate(feats).astype(np.float32)
    np.savez_compressed(target,ids=np.array(got_ids),x=x,encoder='torchvision.resnet18.IMAGENET1K_V1')
    print('image features',x.shape,'seconds',time.time()-start,flush=True)

if __name__=='__main__':
    print('samples',len(ids),'empty_texts',sum(not t for t in texts),flush=True)
    extract_text()
    extract_image()
    print('done',flush=True)
