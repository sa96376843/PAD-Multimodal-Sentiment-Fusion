from pathlib import Path
import time, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
ROOT=Path('/mnt/agents/work'); EXP=ROOT/'experiment'
torch.set_num_threads(2)
manifest=pd.read_csv(EXP/'features/manifest.csv')
ids=manifest.id.astype(int).values; texts=manifest.text.fillna('').tolist()
name='cardiffnlp/twitter-roberta-base-sentiment-latest'
tok=AutoTokenizer.from_pretrained(name); model=AutoModelForSequenceClassification.from_pretrained(name); model.eval()
enc=tok(texts,truncation=True,max_length=96,padding='max_length',return_tensors='pt')
dl=DataLoader(TensorDataset(enc['input_ids'],enc['attention_mask']),batch_size=24)
out=[]; t=time.time()
with torch.no_grad():
 for n,(ii,am) in enumerate(dl):
  out.append(model(input_ids=ii,attention_mask=am).logits.numpy())
  if n%20==0: print(n,len(dl),time.time()-t,flush=True)
z=np.concatenate(out).astype(np.float32)
np.savez_compressed(EXP/'features/text_sentiment_logits.npz',ids=ids,z=z,encoder=name,id2label=str(model.config.id2label))
print(model.config.id2label,z.shape,'seconds',time.time()-t)
