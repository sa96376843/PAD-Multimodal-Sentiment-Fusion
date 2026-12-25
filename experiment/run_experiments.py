"""Protocol-aware multimodal fusion experiments on MVSA-Single.
All model selection uses the training-fold validation partition only.
"""
from pathlib import Path
import argparse, copy, json, math, os, random, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(os.environ.get('MVSA_WORK','/mnt/agents/work'))
EXP=ROOT/'experiment'
PROTO=ROOT/'fair_repo/fair_multimodal_sentiment-main/data/mvsa_single'
OUT=EXP/'results'; OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def metric_dict(y,p):
    pred=p.argmax(1)
    return {'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro')),
            'weighted_f1':float(f1_score(y,pred,average='weighted')),
            'nll':float(log_loss(y,p,labels=[0,1,2]))}


def ece(y,p,bins=15):
    conf=p.max(1); pred=p.argmax(1); correct=(pred==y)
    edges=np.linspace(0,1,bins+1); val=0.
    for i in range(bins):
        m=(conf>edges[i])&(conf<=edges[i+1]) if i else (conf>=edges[i])&(conf<=edges[i+1])
        if m.any(): val += m.mean()*abs(correct[m].mean()-conf[m].mean())
    return float(val)


def temperature_scale(p,T):
    z=np.log(np.clip(p,1e-8,1))/T
    z=z-z.max(1,keepdims=True); z=np.exp(z); return z/z.sum(1,keepdims=True)


def fit_temperature(y,p):
    def obj(logT): return log_loss(y,temperature_scale(p,float(np.exp(logT))),labels=[0,1,2])
    r=minimize_scalar(obj,bounds=(np.log(.4),np.log(4.)),method='bounded')
    return float(np.exp(r.x))


def project_features(train_idx, other_idxs, xt, xv, dtxt=256, dimg=128):
    outs=[]
    for x,dim in [(xt,dtxt),(xv,dimg)]:
        sc=StandardScaler(); a=sc.fit_transform(x[train_idx]); others=[sc.transform(x[i]) for i in other_idxs]
        pca=PCA(n_components=dim,whiten=True,random_state=42)
        a=pca.fit_transform(a); others=[pca.transform(z) for z in others]
        outs.append((a,others,pca.explained_variance_ratio_.sum()))
    return outs


class Branch(nn.Module):
    def __init__(self,din,dh=96,dr=64):
        super().__init__(); self.net=nn.Sequential(nn.LayerNorm(din),nn.Linear(din,dh),nn.GELU(),nn.Dropout(.15),nn.Linear(dh,dr),nn.GELU())
    def forward(self,x): return self.net(x)


class MultiModel(nn.Module):
    def __init__(self,kind,dt,dv,prior_y,prior_t,prior_i,dropout=.1):
        super().__init__(); self.kind=kind; self.dropout=dropout
        self.bt=Branch(dt); self.bv=Branch(dv)
        self.ht=nn.Linear(64,3); self.hv=nn.Linear(64,3)
        self.gate=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,2))
        self.early=nn.Sequential(nn.LayerNorm(dt+dv),nn.Linear(dt+dv,192),nn.GELU(),nn.Dropout(.2),nn.Linear(192,64),nn.GELU(),nn.Linear(64,3))
        self.concat=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,3))
        for name,p in [('y',prior_y),('t',prior_t),('i',prior_i)]:
            self.register_buffer('prior_'+name,p)

    def dirichlet(self,logits,prior):
        e=torch.nn.functional.softplus(logits)+1e-4
        alpha=e+prior.unsqueeze(0)*3.
        s=alpha.sum(1,keepdim=True); return alpha/s,e,3./s

    def logical(self,pt,pi):
        # Class order: neutral=0, positive=1, negative=2.
        # Positive if any positive; otherwise negative if any negative; neutral iff both neutral.
        qp=1-(1-pt[:,1:2])*(1-pi[:,1:2])
        q0=pt[:,0:1]*pi[:,0:1]
        qn=(1-pt[:,1:2])*(1-pi[:,1:2])-q0
        q=torch.cat([q0,qp,qn],1).clamp_min(1e-7)
        return q/q.sum(1,keepdim=True)

    def forward(self,xt,xv,mt=None,mv=None,train=False,deploy=False):
        B=xt.shape[0]
        if mt is None: mt=torch.ones(B,device=xt.device)
        if mv is None: mv=torch.ones(B,device=xv.device)
        if train and self.dropout>0:
            # Never remove both views; modality dropout is shared by all fusion baselines.
            dt=(torch.rand(B,device=xt.device)<self.dropout).float()
            dv=(torch.rand(B,device=xv.device)<self.dropout).float()
            both=(dt*dv).bool(); dt[both]=0; dv[both]=0
            mt=mt*(1-dt); mv=mv*(1-dv)
        rt=self.bt(xt)*mt.unsqueeze(1); rv=self.bv(xv)*mv.unsqueeze(1)
        if self.kind=='text': return {'p':torch.softmax(self.ht(rt),1)}
        if self.kind=='image': return {'p':torch.softmax(self.hv(rv),1)}
        if self.kind=='early': return {'p':torch.softmax(self.early(torch.cat([xt*mt.unsqueeze(1),xv*mv.unsqueeze(1)],1)),1)}
        if self.kind=='gated':
            lt=self.ht(rt); lv=self.hv(rv)
            g=self.gate(torch.cat([rt,rv],1))
            mask=torch.stack([mt,mv],1); g=g.masked_fill(mask<.5,-1e4); g=torch.softmax(g,1)
            logits=g[:,0:1]*lt+g[:,1:2]*lv
            return {'p':torch.softmax(logits,1),'gate':g}
        if self.kind=='ds':
            pt,et,ut=self.dirichlet(self.ht(rt),self.prior_y); pv,ev,uv=self.dirichlet(self.hv(rv),self.prior_y)
            # Available-view fallback; two-view Dempster-Shafer combination.
            bt=pt-ut*self.prior_y.unsqueeze(0); bv=pv-uv*self.prior_y.unsqueeze(0)
            C=torch.einsum('bi,bj->b',bt,bv)-torch.einsum('bi,bi->b',bt,bv)
            denom=(1-C).clamp_min(1e-5).unsqueeze(1)
            b=(bt*bv+bt*uv+bv*ut)/denom
            u=ut*uv/denom
            p=b+self.prior_y.unsqueeze(0)*u
            # If only one view is present, use its Dirichlet expectation.
            both=(mt*mv).unsqueeze(1); p=both*p+(1-both)*(mt.unsqueeze(1)*pt+mv.unsqueeze(1)*pv)/(mt+mv).clamp_min(1).unsqueeze(1)
            p=p/p.sum(1,keepdim=True)
            return {'p':p,'u':u,'aux_p':torch.stack([pt,pv])}
        if self.kind in ['mtl','acmf','aef','lcefr','lcefg']:
            pd=torch.softmax(self.concat(torch.cat([rt,rv],1)),1)
            if self.kind in ['mtl','acmf']:
                if deploy and self.kind=='mtl':
                    return {'p':pd}
                return {'p':pd,'pt':torch.softmax(self.ht(rt),1),'pi':torch.softmax(self.hv(rv),1)}
            pt,et,ut=self.dirichlet(self.ht(rt),self.prior_t)
            pi,ei,ui=self.dirichlet(self.hv(rv),self.prior_i)
            if self.kind=='aef':
                return {'p':pd,'pd':pd,'pt':pt,'pi':pi,'u':torch.cat([ut,ui],1)}
            q=self.logical(pt,pi)
            if self.kind=='lcefr':
                return {'p':pd,'pd':pd,'q':q,'pt':pt,'pi':pi,'u':torch.cat([ut,ui],1)}
            g=self.gate(torch.cat([rt,rv],1)); g=torch.softmax(g,1)
            p=g[:,0:1]*pd+g[:,1:2]*q
            return {'p':p,'pd':pd,'q':q,'pt':pt,'pi':pi,'gate':g,'u':torch.cat([ut,ui],1)}
        if self.kind=='lcef':
            pt,et,ut=self.dirichlet(self.ht(rt),self.prior_t)
            pi,ei,ui=self.dirichlet(self.hv(rv),self.prior_i)
            both=(mt*mv).unsqueeze(1)
            q=self.logical(pt,pi)
            single=(mt.unsqueeze(1)*pt+mv.unsqueeze(1)*pi)/(mt+mv).clamp_min(1).unsqueeze(1)
            q=both*q+(1-both)*single
            return {'p':q,'pt':pt,'pi':pi,'u':torch.cat([ut,ui],1)}
        raise ValueError(self.kind)


def train_teacher(x,y,xv,yv,seed,max_epochs=100):
    seed_all(seed)
    model=nn.Sequential(nn.LayerNorm(x.shape[1]),nn.Linear(x.shape[1],96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,64),nn.GELU(),nn.Linear(64,3))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    freq=np.bincount(y,minlength=3)/len(y); w=1/np.sqrt(np.maximum(freq,1e-5)); w=w/w.mean(); cw=torch.tensor(w,dtype=torch.float32)
    dl=DataLoader(TensorDataset(torch.tensor(x,dtype=torch.float32),torch.tensor(y)),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
    tx=torch.tensor(xv,dtype=torch.float32);best=-1;state=None;pat=0
    for ep in range(max_epochs):
        model.train()
        for bx,by in dl:
            opt.zero_grad();loss=torch.nn.functional.nll_loss(torch.log_softmax(model(bx),1),by,weight=cw);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():p=torch.softmax(model(tx),1).numpy()
        score=f1_score(yv,p.argmax(1),average='macro')
        if score>best+1e-5:best=score;state=copy.deepcopy(model.state_dict());pat=0;best_ep=ep+1
        else:
            pat+=1
            if pat>=15:break
    model.load_state_dict(state);model.eval()
    return model,{'best_epoch':best_ep,'best_val_macro_f1':float(best)}


def train_pad(data,seed=42,max_epochs=100,dropout=.1,aux_weight=.5,distill_weight=.2):
    xt,xv,y,yt,yi,xtv,xvv,yv,ytv,yiv=data
    tt,it=train_teacher(xt,yt,xtv,ytv,seed+11,max_epochs)
    ti,ii=train_teacher(xv,yi,xvv,yiv,seed+23,max_epochs)
    seed_all(seed)
    priors=[torch.tensor(np.bincount(a,minlength=3)/len(a),dtype=torch.float32) for a in [y,yt,yi]]
    model=MultiModel('mtl',xt.shape[1],xv.shape[1],*priors,dropout=dropout)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    weights=[]
    for a in [y,yt,yi]:
        freq=np.bincount(a,minlength=3)/len(a);w=1/np.sqrt(np.maximum(freq,1e-5));w=w/w.mean();weights.append(torch.tensor(w,dtype=torch.float32))
    dl=DataLoader(TensorDataset(torch.tensor(xt,dtype=torch.float32),torch.tensor(xv,dtype=torch.float32),torch.tensor(y),torch.tensor(yt),torch.tensor(yi)),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
    tx=torch.tensor(xtv,dtype=torch.float32);vx=torch.tensor(xvv,dtype=torch.float32);best=-1;state=None;pat=0;history=[]
    for ep in range(max_epochs):
        model.train()
        for bt,bv,by,byt,byi in dl:
            opt.zero_grad();out=model(bt,bv,train=True);p=out['p'].clamp_min(1e-7)
            loss=torch.nn.functional.nll_loss(p.log(),by,weight=weights[0])
            loss=loss+aux_weight*torch.nn.functional.nll_loss(out['pt'].clamp_min(1e-7).log(),byt,weight=weights[1])
            loss=loss+aux_weight*torch.nn.functional.nll_loss(out['pi'].clamp_min(1e-7).log(),byi,weight=weights[2])
            with torch.no_grad():qt=torch.softmax(tt(bt),1);qi=torch.softmax(ti(bv),1)
            loss=loss+distill_weight*(torch.nn.functional.kl_div(out['pt'].clamp_min(1e-7).log(),qt,reduction='batchmean')+torch.nn.functional.kl_div(out['pi'].clamp_min(1e-7).log(),qi,reduction='batchmean'))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        model.eval()
        with torch.no_grad():pv=model(tx,vx)['p'].numpy()
        score=f1_score(yv,pv.argmax(1),average='macro');nll=log_loss(yv,pv,labels=[0,1,2]);history.append({'epoch':ep+1,'val_macro_f1':float(score),'val_nll':float(nll)})
        if score>best+1e-5:best=score;state=copy.deepcopy(model.state_dict());pat=0;best_ep=ep+1
        else:
            pat+=1
            if pat>=15:break
    model.load_state_dict(state);model.eval()
    return model,{'best_epoch':best_ep,'best_val_macro_f1':float(best),'history':history,'teacher_text':it,'teacher_image':ii}


def train_model(kind,data,seed=42,max_epochs=100,dropout=.1,aux_weight=.35,logic_weight=.2,conflict_weight=1.,distill_weight=.2):
    if kind=='pad':return train_pad(data,seed,max_epochs,dropout,aux_weight,distill_weight)
    if kind=='mtlopt':
        kind='mtl';aux_weight=.5
    seed_all(seed)
    xt,xv,y,yt,yi,xtv,xvv,yv,ytv,yiv=data
    priors=[]
    for a in [y,yt,yi]:
        priors.append(torch.tensor(np.bincount(a,minlength=3)/len(a),dtype=torch.float32))
    model=MultiModel(kind,xt.shape[1],xv.shape[1],*priors,dropout=dropout)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    weights=[]
    for a in [y,yt,yi]:
        freq=np.bincount(a,minlength=3)/len(a); w=1/np.sqrt(np.maximum(freq,1e-5)); w=w/w.mean(); weights.append(torch.tensor(w,dtype=torch.float32))
    ds=TensorDataset(torch.tensor(xt,dtype=torch.float32),torch.tensor(xv,dtype=torch.float32),torch.tensor(y),torch.tensor(yt),torch.tensor(yi))
    dl=DataLoader(ds,batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(seed))
    tx=torch.tensor(xtv,dtype=torch.float32); vx=torch.tensor(xvv,dtype=torch.float32)
    best=-1; best_state=None; patience=0; history=[]
    for epoch in range(max_epochs):
        model.train()
        for bt,bv,by,byt,byi in dl:
            opt.zero_grad(); out=model(bt,bv,train=True); p=out['p'].clamp_min(1e-7)
            loss=torch.nn.functional.nll_loss(p.log(),by,weight=weights[0])
            if kind in ['aef','acmf']:
                agree=(byt==byi)
                aw=torch.where(agree,torch.ones_like(byt,dtype=torch.float32),torch.full_like(byt,float(conflict_weight),dtype=torch.float32))
                lt=torch.nn.functional.nll_loss(out['pt'].clamp_min(1e-7).log(),byt,weight=weights[1],reduction='none')
                li=torch.nn.functional.nll_loss(out['pi'].clamp_min(1e-7).log(),byi,weight=weights[2],reduction='none')
                loss=loss+aux_weight*(aw*(lt+li)).mean()
            elif kind in ['mtl','lcef','lcefr','lcefg']:
                loss=loss+aux_weight*torch.nn.functional.nll_loss(out['pt'].clamp_min(1e-7).log(),byt,weight=weights[1])
                loss=loss+aux_weight*torch.nn.functional.nll_loss(out['pi'].clamp_min(1e-7).log(),byi,weight=weights[2])
            if kind in ['lcefr','lcefg']:
                loss=loss+logic_weight*torch.nn.functional.nll_loss(out['pd'].clamp_min(1e-7).log(),by,weight=weights[0])
                loss=loss+logic_weight*torch.nn.functional.nll_loss(out['q'].clamp_min(1e-7).log(),by,weight=weights[0])
            if kind in ['ds','aef','lcef','lcefr','lcefg']:
                loss=loss+.02*((p*(p.log()-np.log(1/3))).sum(1).mean())
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step()
        model.eval()
        with torch.no_grad(): pv=model(tx,vx)['p'].numpy()
        score=f1_score(yv,pv.argmax(1),average='macro'); nll=log_loss(yv,pv,labels=[0,1,2])
        history.append({'epoch':epoch+1,'val_macro_f1':float(score),'val_nll':float(nll)})
        if score>best+1e-5:
            best=score; best_state=copy.deepcopy(model.state_dict()); patience=0; best_epoch=epoch+1
        else:
            patience+=1
            if patience>=15: break
    model.load_state_dict(best_state); model.eval()
    return model,{'best_epoch':best_epoch,'best_val_macro_f1':float(best),'history':history}


def predict(model,xt,xv,mt=None,mv=None,deploy=True):
    with torch.no_grad():
        out=model(torch.tensor(xt,dtype=torch.float32),torch.tensor(xv,dtype=torch.float32),
                  None if mt is None else torch.tensor(mt,dtype=torch.float32),
                  None if mv is None else torch.tensor(mv,dtype=torch.float32),deploy=deploy)
    return {k:(v.numpy() if torch.is_tensor(v) else v) for k,v in out.items()}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--folds',type=int,nargs='+',default=[1]); ap.add_argument('--models',nargs='+',default=['text','image','early','gated','ds','mtl','lcef']); ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--tag',default='pilot'); ap.add_argument('--dataset',choices=['single','multiple'],default='single'); ap.add_argument('--use_sentiment_logits',action='store_true'); args=ap.parse_args()
    proto=ROOT/f'fair_repo/fair_multimodal_sentiment-main/data/mvsa_{args.dataset}'
    featdir=EXP/'features' if args.dataset=='single' else EXP/'features_multiple'
    pairs=pd.read_csv(proto/'valid_pairlist.txt',header=None,names=['id','y','yt','yi'])
    tx=np.load(featdir/'text_features.npz'); vx=np.load(featdir/'image_features.npz')
    assert np.array_equal(tx['ids'],pairs.id.values) and np.array_equal(vx['ids'],pairs.id.values)
    XT=tx['x']; XV=vx['x']; Z=None
    if args.use_sentiment_logits:
        zx=np.load(featdir/'text_sentiment_logits.npz');assert np.array_equal(zx['ids'],pairs.id.values);Z=zx['z']
    Y=pairs.y.values.astype(int); YT=pairs.yt.values.astype(int); YI=pairs.yi.values.astype(int)
    all_records=[]; prediction_frames=[]; run_start=time.time()
    for fold in args.folds:
        tr=pd.read_csv(proto/f'splits/train_{fold}.txt',header=None)[0].values.astype(int)
        va=pd.read_csv(proto/f'splits/val_{fold}.txt',header=None)[0].values.astype(int)
        te=pd.read_csv(proto/f'splits/test_{fold}.txt',header=None)[0].values.astype(int)
        others=[tr,va,te]
        (xtt,(xtr,xta,xte),vart),(xvv,(xvr,xva,xve),varv)=project_features(tr,others,XT,XV)
        if args.use_sentiment_logits:
            zm=Z[tr].mean(0); zs=Z[tr].std(0).clip(1e-4)
            xtt=np.concatenate([xtt,(Z[tr]-zm)/zs],1); xta=np.concatenate([xta,(Z[va]-zm)/zs],1); xte=np.concatenate([xte,(Z[te]-zm)/zs],1)
        # project_features returns training projection followed by the same train in others; retain explicitly.
        print(f'fold {fold}: train={len(tr)} val={len(va)} test={len(te)} PCA text={vart:.3f} image={varv:.3f}',flush=True)
        fold_probs={}; fold_val_probs={}; fold_extra={}
        # Linear probes provide non-neural reference points under identical projected features.
        for name,x in [('text_lr',xtt),('image_lr',xvv)]:
            if name not in args.models and 'all' not in args.models: continue
            xtest,xval=(xte,xta) if name=='text_lr' else (xve,xva)
            clf=LogisticRegression(C=1.0,class_weight='balanced',max_iter=800,solver='lbfgs')
            clf.fit(x,Y[tr]); p=clf.predict_proba(xtest); pv=clf.predict_proba(xval)
            fold_probs[name]=p; fold_val_probs[name]=pv
        if 'sentiment_lr' in args.models and args.use_sentiment_logits:
            clf=LogisticRegression(C=1.0,class_weight='balanced',max_iter=800)
            clf.fit(Z[tr],Y[tr]); fold_probs['sentiment_lr']=clf.predict_proba(Z[te]); fold_val_probs['sentiment_lr']=clf.predict_proba(Z[va])
        for kind in args.models:
            if kind in ['text_lr','image_lr','sentiment_lr','lcefstack','all']: continue
            t0=time.time()
            model,info=train_model(kind,(xtt,xvv,Y[tr],YT[tr],YI[tr],xta,xva,Y[va],YT[va],YI[va]),seed=1000+fold,max_epochs=args.epochs,aux_weight=(.5 if kind in ['mtlopt','pad'] else .35),distill_weight=.4)
            pout=predict(model,xte,xve); vout=predict(model,xta,xva)
            fold_probs[kind]=pout['p']; fold_val_probs[kind]=vout['p']; fold_extra[kind]=pout
            print(f'  {kind:10s} epoch={info["best_epoch"]:3d} valF1={info["best_val_macro_f1"]:.4f} test={metric_dict(Y[te],pout["p"])["macro_f1"]:.4f} sec={time.time()-t0:.1f}',flush=True)
            with open(OUT/f'{args.tag}_history_{kind}_fold{fold}.json','w') as f: json.dump(info,f)
        if 'text' in fold_probs and 'image' in fold_probs:
            fold_probs['late']=(fold_probs['text']+fold_probs['image'])/2
            fold_val_probs['late']=(fold_val_probs['text']+fold_val_probs['image'])/2
        if 'lcefstack' in args.models:
            keys=['ds','mtl','lcef']
            assert all(k in fold_probs for k in keys)
            sv=np.concatenate([np.log(np.clip(fold_val_probs[k],1e-6,1)) for k in keys],1)
            se=np.concatenate([np.log(np.clip(fold_probs[k],1e-6,1)) for k in keys],1)
            stacker=LogisticRegression(C=.1,class_weight='balanced',max_iter=1000)
            stacker.fit(sv,Y[va]); fold_probs['lcefstack']=stacker.predict_proba(se); fold_val_probs['lcefstack']=stacker.predict_proba(sv)
        for name,p in fold_probs.items():
            pv=fold_val_probs[name]; T=fit_temperature(Y[va],pv); pc=temperature_scale(p,T)
            for cal,pp in [('raw',p),('ts',pc)]:
                m=metric_dict(Y[te],pp); m['ece']=ece(Y[te],pp); m.update({'dataset':args.dataset,'fold':fold,'model':name,'calibration':cal,'temperature':T})
                all_records.append(m)
            prediction_frames.append(pd.DataFrame({'dataset':args.dataset,'fold':fold,'row':te,'id':pairs.id.values[te],'y':Y[te],'yt':YT[te],'yi':YI[te],'model':name,'p0':p[:,0],'p1':p[:,1],'p2':p[:,2],'temperature':T}))
        pd.DataFrame(all_records).to_csv(OUT/f'{args.tag}_metrics_partial.csv',index=False)
        pd.concat(prediction_frames,ignore_index=True).to_csv(OUT/f'{args.tag}_predictions_partial.csv',index=False)
    metrics=pd.DataFrame(all_records); preds=pd.concat(prediction_frames,ignore_index=True)
    metrics.to_csv(OUT/f'{args.tag}_metrics.csv',index=False); preds.to_csv(OUT/f'{args.tag}_predictions.csv',index=False)
    summary=metrics.groupby(['model','calibration'])[['accuracy','macro_f1','weighted_f1','nll','ece']].agg(['mean','std']).reset_index()
    summary.to_csv(OUT/f'{args.tag}_summary.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    print('total seconds',time.time()-run_start,flush=True)

if __name__=='__main__': main()
