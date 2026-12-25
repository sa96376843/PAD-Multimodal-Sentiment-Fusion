"""Publication-quality vector figures generated exclusively from experiment outputs."""
from pathlib import Path
import argparse, math, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Omit optional device-pixel information when subsetting Arial for vector PDFs.
from fontTools import subset
if hasattr(subset.Options,'_drop_tables_default'):
    subset.Options._drop_tables_default = list(subset.Options._drop_tables_default)+['VDMX','hdmx']
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Wedge, Polygon
from scipy.stats import t as tdist

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['MVSA_WORK']) if 'MVSA_WORK' in os.environ else (HERE if (HERE/'analysis').exists() else next(HERE.parent.glob('*LaTeX*/PAD_reproducibility')))
AN=ROOT/'analysis'
OUT=Path(os.getenv('PAD_FIGURE_DIR',HERE/'paper/figures'))
OUT.mkdir(parents=True,exist_ok=True)
palette=['#F7FBF5','#E1F0E4','#C7E0D1','#9DC499','#5E8F6A','#A7B688','#DCC6EA','#A987C9','#B7C5A7','#2F4F3A','#6B7280']
# Purple and teal outlines darkened from the project palette for print.
COLORS=dict(early=palette[-1],ds='#817148',mtlopt='#5E8F6A',pad='#724596')
LS=dict(early=':',ds='-.',mtlopt='--',pad='-')
MK=dict(early='v',ds='D',mtlopt='s',pad='o')
def legend(fig,keys=None):
    keys=keys or COLORS
    fig.legend(handles=[plt.Line2D([],[],marker=MK[m],ls=LS[m],ms=4,lw=1.2,color=COLORS[m],label=LABELS[m]) for m in keys],ncol=len(keys),loc='upper center',bbox_to_anchor=(.5,1.04),columnspacing=1.4)
LABELS={'text_lr':'Text LR','image_lr':'Image LR','text':'Text NN','image':'Image NN','early':'Early','late':'Late','gated':'Gated','ds':'Dempster–Shafer','mtl':'MTL','mtlopt':'MTLopt','lcef':'LCEF','pad':'PAD'}
CLASS=['#596875','#376944','#714797']
plt.rcParams.update({'font.family':'Arial','font.size':8.2,'axes.titlesize':8.8,'axes.labelsize':8.2,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3,
    'legend.frameon':False,'figure.dpi':160,'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42})

def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf',metadata={'CreationDate':None},bbox_inches='tight',pad_inches=.04)
    fig.savefig(OUT/f'{name}.png',bbox_inches='tight',pad_inches=.04,dpi=320)
    plt.close(fig)

def mean_ci(x):
    x=np.asarray(x,float);m=x.mean();sd=x.std(ddof=1);q=tdist.ppf(.975,len(x)-1);return m,m-q*sd/np.sqrt(len(x)),m+q*sd/np.sqrt(len(x))

def labels_cm():
    from matplotlib.colors import LinearSegmentedColormap
    cm=LinearSegmentedColormap.from_list('greens',[palette[0],palette[2],palette[4],palette[9]])
    names=['Neutral','Positive','Negative']
    for flow in (True,False):
        fig,axes=plt.subplots(1,4,figsize=(6.43,1.74 if flow else 1.94))
        for j,ax in enumerate(axes):
            ds=['Single','Multiple'][j//2]
            if flow:
                p=pd.read_csv(ROOT/f'fair_repo/fair_multimodal_sentiment-main/data/mvsa_{ds.lower()}/valid_pairlist.txt',header=None,names=['id','y','yt','yi'])
                a=p.yt if j%2==0 else p.yi
                b=p.y
                title=['Text','Image'][j%2]
            else:
                p=pd.read_csv(ROOT/f'experiment/results/{ds.lower()}_full_predictions.csv')
                m=['mtlopt','pad'][j%2];p=p[p.model==m]
                a=p.y
                b=p[['p0','p1','p2']].to_numpy().argmax(1)
                title=LABELS[m]
            counts=np.bincount(a*3+b,minlength=9).reshape(3,3)
            frac=counts/counts.sum(1,keepdims=True)
            ax.imshow(frac,cmap=cm,vmin=0,vmax=1,aspect='auto')
            ax.set_xticks(range(3),['Neu','Pos','Neg'])
            ax.set_yticks(range(3),names if j==0 else [])
            ax.tick_params(length=0,pad=3)
            ax.set_title('abcd'[j]+'  '+ds+' / '+title,weight='bold',loc='center',fontsize=8.1)
            for sp in ax.spines.values():sp.set_visible(False)
            for r,c in np.ndindex(3,3):
                txt=f'{counts[r,c]}' if flow else f'{counts[r,c]}\n{frac[r,c]:.1%}'
                ax.text(c,r,txt,ha='center',va='center',color='white' if frac[r,c]>.64 else '#182C23',fontsize=7.6)
        fig.subplots_adjust(left=.087,right=.99,top=.83,bottom=.17,wspace=.11)
        save(fig,'label_flow' if flow else 'confusion_matrices')

def paired_folds():
    d=pd.read_csv(AN/'main_fold_metrics.csv');pw=pd.read_csv(AN/'pairwise.csv')
    fig,axes=plt.subplots(2,2,figsize=(6.44,4.95),gridspec_kw={'width_ratios':[.88,1.35]})
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0];p=d[(d.dataset==ds)&d.model.isin(['pad','mtlopt'])].pivot(index='fold',columns='model',values='macro_f1')
        ys=np.arange(len(p),0,-1)
        for y,(fold,r) in zip(ys,p.iterrows()):
            color='#97A59D'
            ax.plot([r['mtlopt'],r['pad']],[y,y],color=color,lw=1.2,zorder=1)
            ax.scatter(r['mtlopt'],y,s=20,marker='s',facecolor='white',edgecolor=COLORS['mtlopt'],zorder=2)
            ax.scatter(r['pad'],y,s=12,color=COLORS['pad'],zorder=3)
        ax.set_yticks(ys,[f'Fold {i}' for i in p.index]);ax.set_xlabel('Macro-F1');ax.set_title(f'{"ac"[row]}  {ds} folds',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
        ax=axes[row,1];q=pw[pw.dataset==ds].set_index('baseline').loc[[k for k in LABELS if k!='pad'][::-1]].reset_index();y=np.arange(len(q))
        for i,(_,r) in enumerate(q.iterrows()):
            color=COLORS['pad'] if r.p_holm<.05 and r.delta>0 else (COLORS['mtlopt'] if r.p_holm<.05 else '#546E7A')
            ax.plot([r.ci_low,r.ci_high],[i,i],color=color,lw=1.2);ax.scatter(r.delta,i,s=16,marker='D' if r.p_holm<.05 else 'o',color=color,zorder=3)
        ax.axvline(0,color='black',lw=.7,ls='--');ax.set_yticks(y,[LABELS.get(x,x) for x in q.baseline]);ax.set_xlabel('Macro-F1 difference (PAD − baseline)');ax.set_title(f'{"bd"[row]}  {ds} contrasts',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
    legend(fig,['mtlopt','pad']);fig.subplots_adjust(left=.10,right=.98,bottom=.09,top=.89,hspace=.57,wspace=.70);save(fig,'paired_folds')

def robustness():
    d=pd.read_csv(AN/'robustness_metrics.csv');fig,axes=plt.subplots(2,3,figsize=(6.44,3.38))
    specs=[('missing_text',[0,25,50,75,100],'Text missing (%)','missing_text_'),('missing_image',[0,25,50,75,100],'Image missing (%)','missing_image_'),('noise',[0,25,50,100],'Noise SD (PCA units)','noise_')]
    for row,ds in enumerate(['Single','Multiple']):
        for col,(name,xvals,xlabel,prefix) in enumerate(specs):
            ax=axes[row,col]
            for model in ['early','ds','mtlopt','pad']:
                means=[];los=[];his=[]
                for x in xvals:
                    cond='clean' if x==0 else f'{prefix}{x}';v=d[(d.dataset==ds)&(d.model==model)&(d.condition==cond)].macro_f1
                    m,lo,hi=mean_ci(v);means.append(m);los.append(lo);his.append(hi)
                x=np.array(xvals)/(1 if name!='noise' else 100);means=np.array(means)
                ax.plot(x,means,marker=MK[model],ls=LS[model],ms=3,lw=1.2,color=COLORS[model],label=LABELS[model]);ax.fill_between(x,los,his,color=COLORS[model],alpha=.10,lw=0)
            ax.set_xlabel(xlabel);ax.set_ylabel('Macro-F1' if col==0 else '');ax.grid(alpha=.18);ax.set_title(f'{"abcdef"[3*row+col]}  {ds}',loc='left',fontweight='bold')
            ax.set_xticks(x);ax.set_ylim(.295,.66)
    legend(fig);fig.subplots_adjust(left=.093,right=.977,top=.84,bottom=.15,wspace=.32,hspace=.94);save(fig,'robustness_frontiers')

def conflict_class():
    d=pd.read_csv(AN/'fold_subgroups.csv');c=pd.read_csv(AN/'class_recall.csv')
    fig,axes=plt.subplots(2,2,figsize=(6.44,3.65),gridspec_kw={'width_ratios':[.85,1.15]})
    rng=np.random.default_rng(2026)
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0]
        for yi,stratum in enumerate(['agree','conflict']):
            q=d[(d.dataset==ds)&(d.stratum==stratum)].pivot(index='fold',columns='model',values='macro_f1');delta=q['pad']-q['mtlopt']
            y=1-yi;ax.scatter(delta,np.full(len(delta),y)+rng.uniform(-.06,.06,len(delta)),s=12,color='#849A8C',alpha=.8)
            m,lo,hi=mean_ci(delta);ax.plot([lo,hi],[y,y],color=COLORS['pad'],lw=2);ax.scatter(m,y,s=22,color=COLORS['pad'],zorder=3)
        ax.axvline(0,color='black',lw=.7,ls='--');ax.set_ylim(-.46,1.46);ax.set_yticks([1,0],['Agreement','Conflict']);ax.set_xlabel('PAD − MTLopt macro-F1');ax.set_title(f'{"ac"[row]}  {ds} strata',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
        ax=axes[row,1];q=c[c.dataset==ds]
        for i,cls in enumerate(['Neutral','Positive','Negative']):
            h=q[q['class']==cls].set_index('model');a=h.loc['mtlopt','recall'];b=h.loc['pad','recall']
            ax.plot([a,b],[i,i],color='#B0BEC5',lw=2);ax.scatter(a,i,s=27,marker="s",facecolor='white',edgecolor=COLORS['mtlopt'],lw=1.5);ax.scatter(b,i,s=13,color=COLORS['pad'])
            ax.text(max(a,b)+.04,i,f'{b-a:+.3f}',va='center',fontsize=7.8,color='#455A64')
        ax.set_ylim(-.42,2.42);ax.set_yticks(range(3),['Neutral','Positive','Negative']);ax.set_xlim(0,1.16);ax.set_xlabel('Pooled class recall');ax.set_title(f'{"bd"[row]}  {ds} recall',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
    legend(fig,['mtlopt','pad']);fig.subplots_adjust(left=.13,right=.984,top=.85,bottom=.14,wspace=.47,hspace=.82);save(fig,'conflict_class')

def calibration_risk():
    r=pd.read_csv(AN/'reliability.csv');c=pd.read_csv(AN/'risk_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(6.44,3.65))
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0];ax.plot([0,1],[0,1],ls='--',color='#78909C',lw=1,label='Perfect calibration')
        for model in ['early','ds','mtlopt','pad']:
            q=r[(r.dataset==ds)&(r.model==model)];size=6+28*q['count']/q['count'].max()
            ax.plot(q.confidence,q.accuracy,color=COLORS[model],ls=LS[model],lw=1.2,alpha=.8)
            ax.scatter(q.confidence,q.accuracy,s=size,marker=MK[model],color=COLORS[model],alpha=.75,label=LABELS[model],edgecolor='white',lw=.4)
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel('Mean predicted confidence');ax.set_ylabel('Observed accuracy');ax.set_title(f'{"ac"[row]}  {ds} reliability',loc='left',fontweight='bold');ax.grid(alpha=.15)
        ax=axes[row,1]
        for model in ['early','ds','mtlopt','pad']:
            q=c[(c.dataset==ds)&(c.model==model)];ax.plot(q.coverage,q.risk,color=COLORS[model],ls=LS[model],lw=1.5,label=LABELS[model])
            q80=q.iloc[(q.coverage-.8).abs().argmin()];ax.scatter(q80.coverage,q80.risk,s=19,marker=MK[model],color=COLORS[model])
        ax.set_xlim(.1,1);ax.set_ylim(0,.55);ax.set_xlabel('Coverage (retained fraction)');ax.set_ylabel('Selective error');ax.set_title(f'{"bd"[row]}  {ds} risk',loc='left',fontweight='bold');ax.grid(alpha=.18)
    legend(fig);fig.subplots_adjust(left=.092,right=.979,top=.85,bottom=.14,wspace=.36,hspace=.86);save(fig,'calibration_risk')

def xy_simplex(p):
    p0,p1,p2=p;return np.array([p2+.5*p0,np.sqrt(3)/2*p0])
def simplex_migration():
    d=pd.read_csv(AN/'simplex.csv');fig,axes=plt.subplots(2,2,figsize=(6.44,4.16),gridspec_kw={'width_ratios':[1,1.25]})
    tri=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2],[0,0]])
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0];ax.plot(tri[:,0],tri[:,1],color='#546E7A',lw=1)
        for frac in [.25,.5,.75]:
            a=xy_simplex((frac,0,1-frac));b=xy_simplex((frac,1-frac,0));ax.plot([a[0],b[0]],[a[1],b[1]],color='#ECEFF1',lw=.7)
        ax.text(-.03,-.185,'Positive',ha='center',fontweight='bold',color=CLASS[1]);ax.text(1.03,-.185,'Negative',ha='center',fontweight='bold',color=CLASS[2]);ax.text(.5,.93,'Neutral',ha='center',fontweight='bold',color=CLASS[0])
        zoom=axes[row,1];points=[]
        for stratum,marker in [('agree','o'),('conflict','^')]:
            q=d[(d.dataset==ds)&(d.stratum==stratum)].set_index('condition');start=xy_simplex(q.loc['clean',['p0','p1','p2']].values.astype(float));points.append(start)
            for target in [ax,zoom]:target.scatter(*start,s=19,marker=marker,color='#263238',zorder=4)
            for condition,color,label in [('missing_text_100','#396E49','No text'),('missing_image_100','#724596','No image')]:
                end=xy_simplex(q.loc[condition,['p0','p1','p2']].values.astype(float));points.append(end);v=end-start
                for target in [ax,zoom]:
                    target.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',shrinkA=1,shrinkB=1.7,color=color,lw=1.1,linestyle='--' if label=='No image' else '-',mutation_scale=8))
                    target.scatter(*end,s=15 if target is zoom else 6,marker=marker,color=color,edgecolor='white',lw=.4,zorder=4)
                
        ax.set_title(f'{"ac"[row]}  {ds}',fontweight='bold',loc='left');ax.set_xlim(-.12,1.12);ax.set_ylim(-.28,1.13);ax.set_aspect('equal');ax.axis('off')
        points=np.array(points);center=points.mean(0);span=np.maximum(points.max(0)-points.min(0),.025)*.72
        zoom.set_xlim(points[:,0].min()-span[0],points[:,0].max()+span[0]);zoom.set_ylim(points[:,1].min()-span[1],points[:,1].max()+span[1])
        zoom.set_title(f'{"bd"[row]}  {ds} detail',fontweight='bold',loc='left');zoom.set_xlabel('Barycentric x');zoom.set_ylabel('Barycentric y');zoom.grid(alpha=.18)
        zoom.scatter([],[],marker='o',color='#263238',label='Clean / agreement');zoom.scatter([],[],marker='^',color='#263238',label='Clean / conflict')
    handles=[plt.Line2D([],[],color='#263238',marker='o',label='Agreement'),plt.Line2D([],[],color='#263238',marker='^',label='Conflict'),plt.Line2D([],[],color='#396E49',label='No text'),plt.Line2D([],[],color='#724596',ls='--',label='No image')]
    fig.legend(handles=handles,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.02));fig.subplots_adjust(left=.04,right=.98,top=.84,bottom=.13,hspace=.76,wspace=.27);save(fig,'simplex_migration')

def efficiency():
    frames=[]
    for ds in ['Single','Multiple']:
        t=pd.read_csv(AN/f'{ds.lower()}_timings.csv').groupby('model').agg({'train_seconds':'mean','inference_ms_per_sample':'mean'}).reset_index();t['dataset']=ds
        f=pd.read_csv(AN/'main_fold_metrics.csv');f=f[f.dataset==ds].groupby('model').macro_f1.mean();t['macro_f1']=t.model.map(f);frames.append(t)
    d=pd.concat(frames)
    fig,axes=plt.subplots(1,2,figsize=(6.43,1.95))
    for i,ax in enumerate(axes):
        field=['train_seconds','macro_f1'][i]
        q=d.pivot(index='model',columns='dataset',values=field).loc[['pad','mtlopt','early','ds','gated','lcef']]
        for j,(m,r) in enumerate(q.iterrows()):
            col=COLORS.get(m,'#5A625B')
            ax.plot([r.Single,r.Multiple],[j,j],color='#B7C5A7',zorder=0)
            ax.plot(r.Single,j,'s',mfc='white',mec=col,ms=5)
            ax.plot(r.Multiple,j,'o',color=col,ms=3.6)
        ax.set_yticks(range(len(q)),[LABELS[m] for m in q.index]);ax.set_ylim(5.5,-.5)
        ax.set_title(['a  Training time per fold (s)','b  Clean macro-F1'][i],loc='left',weight='bold')
        ax.grid(axis='x',alpha=.2)
        if not i:ax.set_xlim(left=0)
    fig.subplots_adjust(left=.17,right=.98,bottom=.16,top=.84,wspace=.68)
    save(fig,'efficiency_frontier')

def training_dynamics():
    fig,axes=plt.subplots(1,3,figsize=(6.44,1.92))
    for ax,fold in zip(axes,[1,2,3]):
        for model in ['mtlopt','pad']:
            import json
            h=json.loads((ROOT/f'experiment/results/single_full_history_{model}_fold{fold}.json').read_text())
            hist=h['history'];x=[z['epoch'] for z in hist];y=[z['val_macro_f1'] for z in hist]
            ax.plot(x,y,color=COLORS[model],ls=LS[model],lw=1.3,label=LABELS[model]);ax.scatter(h['best_epoch'],h['best_val_macro_f1'],s=20,marker=MK[model],color=COLORS[model],zorder=3)
        ax.set_title(f'Single fold {fold}',loc='left',fontweight='bold');ax.set_xlabel('Epoch');ax.set_ylabel('Validation macro-F1' if fold==1 else '');ax.grid(alpha=.18)
    legend(fig,['mtlopt','pad']);fig.subplots_adjust(left=.095,right=.99,bottom=.26,top=.74,wspace=.37);save(fig,'training_dynamics')

def hyperparameter_landscape():
    import json
    h=json.loads((ROOT/'experiment/results/hparam_folds23.json').read_text())
    d=pd.DataFrame([{'kind':z['kind'],'aux':z['aw'],'distill':z['dw'],'fold':z['fold'],'val_f1':z['val']['macro_f1']} for z in h])
    fig,axes=plt.subplots(1,4,figsize=(6.44,1.94),sharey=True)
    for ax,(kind,dw) in zip(axes,[('mtl',0.),('pad',.1),('pad',.2),('pad',.4)]):
        q=d[(d.kind==kind)&(d.distill==dw)]
        for fold,g in q.groupby('fold'):
            g=g.sort_values('aux');ax.plot(g.aux,g.val_f1,marker='o' if fold==2 else 's',color=COLORS['mtlopt' if fold==2 else 'pad'],ls='--' if fold==2 else ':',ms=3,lw=1,label=f'Fold {fold}')
        mean=q.groupby('aux').val_f1.mean();ax.plot(mean.index,mean.values,color='black',lw=1.3,marker='.',ms=4,label='Mean')
        ax.set_title(('MTL' if kind=='mtl' else 'PAD')+f', γ={dw:g}',fontweight='bold',fontfamily='DejaVu Sans');ax.set_xlabel('Weight λ',fontfamily='DejaVu Sans');ax.set_xticks(mean.index);ax.grid(alpha=.18)
    axes[0].set_ylabel('Validation macro-F1');fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.5,1.06));fig.subplots_adjust(left=.10,right=.98,bottom=.26,top=.74,wspace=.23);save(fig,'hyperparameter_landscape')



if __name__=='__main__':
    for draw in (labels_cm,paired_folds,robustness,conflict_class,calibration_risk,simplex_migration,efficiency,training_dynamics,hyperparameter_landscape):
        draw()
