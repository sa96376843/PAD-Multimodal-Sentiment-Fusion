import sys, numpy as np, pandas as pd, torch, time
sys.path.insert(0,'/mnt/agents/work/experiment')
from run_experiments import *
pairs=pd.read_csv(PROTO/'valid_pairlist.txt',header=None,names=['id','y','yt','yi'])
XT=np.load(EXP/'features/text_features.npz')['x']; XV=np.load(EXP/'features/image_features.npz')['x']; Z=np.load(EXP/'features/text_sentiment_logits.npz')['z']
Y=pairs.y.values.astype(int); YT=pairs.yt.values.astype(int); YI=pairs.yi.values.astype(int)
tr=pd.read_csv(PROTO/'splits/train_1.txt',header=None)[0].values.astype(int); va=pd.read_csv(PROTO/'splits/val_1.txt',header=None)[0].values.astype(int); te=pd.read_csv(PROTO/'splits/test_1.txt',header=None)[0].values.astype(int)
(xtt,(xtr,xta,xte),_),(xvv,(xvr,xva,xve),_)=project_features(tr,[tr,va,te],XT,XV)
# The same three sentiment-logit dimensions are appended for every model.
def addz(x,idx):
 z=Z[idx]; return np.concatenate([x,(z-Z[tr].mean(0))/Z[tr].std(0).clip(1e-4)],1)
xtt=addz(xtt,tr); xta=addz(xta,va); xte=addz(xte,te)
outs={}
for kind in ['text','image','early','ds','mtl','lcef']:
 m,info=train_model(kind,(xtt,xvv,Y[tr],YT[tr],YI[tr],xta,xva,Y[va],YT[va],YI[va]),seed=1001,max_epochs=100)
 outs[kind]=(predict(m,xta,xva),predict(m,xte,xve))
 print(kind,info['best_epoch'],'val',metric_dict(Y[va],outs[kind][0]['p']),'test',metric_dict(Y[te],outs[kind][1]['p']),flush=True)
# A zero-shot reference uses exactly the same external sentiment pretraining.
for C in [.03,.1,.3,1.]:
 def feats(keys,idx,split):
  arr=[]
  for k in keys:
   p=outs[k][0 if split=='val' else 1]['p']; arr.append(np.log(np.clip(p,1e-6,1)))
  return np.concatenate(arr,1)
 keys=['ds','mtl','lcef']
 xv=feats(keys,va,'val'); xe=feats(keys,te,'test')
 clf=LogisticRegression(C=C,class_weight='balanced',max_iter=1000)
 clf.fit(xv,Y[va]); pv=clf.predict_proba(xv); pe=clf.predict_proba(xe)
 print('STACK C',C,'val',metric_dict(Y[va],pv),'test',metric_dict(Y[te],pe),flush=True)
# A threshold-moving reference isolates decision calibration from structured stacking.
from scipy.optimize import differential_evolution
p=outs['mtl'][0]['p']; pt=outs['mtl'][1]['p']
def apply_bias(p,b):
 q=p*np.exp(np.concatenate([[0.],b]))[None,:]; return q/q.sum(1,keepdims=True)
def obj(b): return -f1_score(Y[va],apply_bias(p,b).argmax(1),average='macro')
r=differential_evolution(obj,[(-1,1),(-1,1)],seed=42,tol=1e-5,popsize=10,maxiter=40,polish=True)
print('BIAS',r.x,'val',metric_dict(Y[va],apply_bias(p,r.x)),'test',metric_dict(Y[te],apply_bias(pt,r.x)))
