"""Publication-quality vector figures generated exclusively from experiment outputs."""
from pathlib import Path
import argparse, math, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Wedge, Polygon
from scipy.stats import t as tdist

ROOT=Path(os.environ.get('MVSA_WORK','/mnt/agents/work'));AN=ROOT/'analysis';OUT=ROOT/'paper/figures';OUT.mkdir(parents=True,exist_ok=True)
COLORS={'early':'#4776B4','ds':'#4C9A70','mtlopt':'#D55E00','pad':'#7A5195'}
LABELS={'text_lr':'Text LR','image_lr':'Image LR','text':'Text NN','image':'Image NN','early':'Early','late':'Late','gated':'Gated','ds':'Dempster–Shafer','mtl':'MTL','mtlopt':'MTLopt','lcef':'LCEF','pad':'PAD'}
CLASS=['#607D8B','#009E73','#D55E00']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':10,'axes.labelsize':9,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.major.size':3,'ytick.major.size':3,
    'legend.frameon':False,'figure.dpi':160,'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42})

def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight',pad_inches=.04)
    fig.savefig(OUT/f'{name}.png',bbox_inches='tight',pad_inches=.04,dpi=240)
    plt.close(fig)

def mean_ci(x):
    x=np.asarray(x,float);m=x.mean();sd=x.std(ddof=1);q=tdist.ppf(.975,len(x)-1);return m,m-q*sd/np.sqrt(len(x)),m+q*sd/np.sqrt(len(x))

def polar(theta,r=1.):return np.array([r*np.cos(theta),r*np.sin(theta)])

def chord_panel(ax,p,title):
    # Every pair contributes one text-to-combined and one image-to-combined flow.
    counts=np.zeros((6,3),int)
    for j in range(3):
        counts[j]=[(int(((p.yt==j)&(p.y==c)).sum())) for c in range(3)]
        counts[3+j]=[(int(((p.yi==j)&(p.y==c)).sum())) for c in range(3)]
    totals=counts.sum(1);right_tot=2*p.y.value_counts().sort_index().values
    left_bounds={};right_bounds={}
    left_start=np.deg2rad(100);left_span=np.deg2rad(160);right_start=np.deg2rad(-80);right_span=np.deg2rad(160)
    cursor=left_start
    for j,total in enumerate(totals):
        width=left_span*total/totals.sum();left_bounds[j]=[cursor,cursor+width];cursor+=width
    cursor=right_start
    for c,total in enumerate(right_tot):
        width=right_span*total/right_tot.sum();right_bounds[c]=[cursor,cursor+width];cursor+=width
    # Allocate right arc segments in source order, preserving exact integer flows.
    rc={c:[right_bounds[c][0]]*6 for c in range(3)};cursors={c:right_bounds[c][0] for c in range(3)}
    for c in range(3):
        for j in range(6):
            rc[c][j]=cursors[c];cursors[c]+=right_span*counts[j,c]/right_tot.sum()
    for j in range(6):
        a0=left_bounds[j][0]
        for c in range(3):
            width=left_span*counts[j,c]/totals.sum();a1=a0+width
            b0=rc[c][j];b1=b0+right_span*counts[j,c]/right_tot.sum()
            p0,p1,p2,p3=polar(a0,.94),polar(a1,.94),polar(b0,.94),polar(b1,.94)
            verts=[p0,[0,0],[0,0],p2,p3,[0,0],[0,0],p1,p0]
            codes=[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MplPath(verts,codes),facecolor=CLASS[c],edgecolor='none',alpha=.24))
            a0=a1
    names=['Text N','Text P','Text −','Image N','Image P','Image −']
    for j,(a0,a1) in left_bounds.items():
        ax.add_patch(Wedge((0,0),1,np.rad2deg(a0),np.rad2deg(a1),width=.045,facecolor=CLASS[j%3],edgecolor='white',lw=.5))
        mid=(a0+a1)/2;pos=polar(mid,1.13);ax.text(*pos,f'{names[j]}\n{totals[j]:,}',ha='center',va='center',fontsize=6.5)
    for c,(b0,b1) in right_bounds.items():
        ax.add_patch(Wedge((0,0),1,np.rad2deg(b0),np.rad2deg(b1),width=.045,facecolor=CLASS[c],edgecolor='white',lw=.5))
        mid=(b0+b1)/2;pos=polar(mid,1.13);ax.text(*pos,f'Combined {["N","P","−"][c]}\n{right_tot[c]//2:,}',ha='center',va='center',fontsize=6.5)
    agree=(p.yt==p.yi).mean();ax.text(0,-1.34,f'{len(p):,} valid pairs  •  {agree:.1%} view agreement',ha='center',fontsize=8,color='#37474F')
    ax.set_title(title,pad=8,fontweight='bold');ax.set_xlim(-1.48,1.48);ax.set_ylim(-1.42,1.25);ax.set_aspect('equal');ax.axis('off')

def label_flow():
    fig,axes=plt.subplots(1,2,figsize=(12,5.6))
    for ax,ds,slug in zip(axes,['MVSA-Single','MVSA-Multiple'],['mvsa_single','mvsa_multiple']):
        p=pd.read_csv(ROOT/f'fair_repo/fair_multimodal_sentiment-main/data/{slug}/valid_pairlist.txt',header=None,names=['id','y','yt','yi'])
        chord_panel(ax,p,ds)
    fig.text(.5,.015,'Neutral (N), positive (P), and negative (−). Each pair contributes one text flow and one image flow to its combined label.',ha='center',fontsize=8,color='#455A64')
    fig.subplots_adjust(wspace=.18,bottom=.08);save(fig,'label_flow')

def paired_folds():
    d=pd.read_csv(AN/'main_fold_metrics.csv');pw=pd.read_csv(AN/'pairwise.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,7.4),gridspec_kw={'width_ratios':[.88,1.35]})
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0];p=d[(d.dataset==ds)&d.model.isin(['pad','mtlopt'])].pivot(index='fold',columns='model',values='macro_f1')
        ys=np.arange(len(p),0,-1)
        for y,(fold,r) in zip(ys,p.iterrows()):
            color='#7A5195' if r['pad']>=r['mtlopt'] else '#C44E52'
            ax.plot([r['mtlopt'],r['pad']],[y,y],color=color,lw=1.2,zorder=1)
            ax.scatter(r['mtlopt'],y,s=24,facecolor='white',edgecolor=COLORS['mtlopt'],zorder=2)
            ax.scatter(r['pad'],y,s=27,color=COLORS['pad'],zorder=3)
        ax.set_yticks(ys,[f'Fold {i}' for i in p.index]);ax.set_xlabel('Macro-F1');ax.set_title(f'{ds}: fold-paired MTLopt → PAD',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
        ax=axes[row,1];q=pw[pw.dataset==ds].sort_values('delta');y=np.arange(len(q))
        for i,(_,r) in enumerate(q.iterrows()):
            color='#7A5195' if r.p_holm<.05 and r.delta>0 else ('#C44E52' if r.p_holm<.05 else '#546E7A')
            ax.plot([r.ci_low,r.ci_high],[i,i],color=color,lw=1.2);ax.scatter(r.delta,i,s=30,color=color,zorder=3)
        ax.axvline(0,color='black',lw=.7,ls='--');ax.set_yticks(y,[LABELS.get(x,x) for x in q.baseline]);ax.set_xlabel('PAD − baseline macro-F1 (95% t interval)');ax.set_title(f'{ds}: paired effect sizes',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
    handles=[plt.Line2D([],[],marker='o',color='none',markerfacecolor='white',markeredgecolor=COLORS['mtlopt'],label='MTLopt'),plt.Line2D([],[],marker='o',color=COLORS['pad'],label='PAD')]
    fig.legend(handles=handles,loc='upper center',ncol=2,bbox_to_anchor=(.25,1.02));fig.tight_layout(h_pad=2.2);save(fig,'paired_folds')

def robustness():
    d=pd.read_csv(AN/'robustness_metrics.csv');fig,axes=plt.subplots(2,3,figsize=(12,6.7))
    specs=[('missing_text',[0,25,50,75,100],'Text missing (%)','missing_text_'),('missing_image',[0,25,50,75,100],'Image missing (%)','missing_image_'),('noise',[0,25,50,100],'Noise σ / PCA s.d.','noise_')]
    for row,ds in enumerate(['Single','Multiple']):
        for col,(name,xvals,xlabel,prefix) in enumerate(specs):
            ax=axes[row,col]
            for model in ['early','ds','mtlopt','pad']:
                means=[];los=[];his=[]
                for x in xvals:
                    cond='clean' if x==0 else f'{prefix}{x}';v=d[(d.dataset==ds)&(d.model==model)&(d.condition==cond)].macro_f1
                    m,lo,hi=mean_ci(v);means.append(m);los.append(lo);his.append(hi)
                x=np.array(xvals)/(100 if name!='noise' else 100);means=np.array(means)
                ax.plot(x,means,marker='o',ms=3.5,lw=1.5,color=COLORS[model],label=LABELS[model]);ax.fill_between(x,los,his,color=COLORS[model],alpha=.10,lw=0)
            ax.set_xlabel(xlabel);ax.set_ylabel('Macro-F1' if col==0 else '');ax.grid(alpha=.18);ax.set_title(f'{ds}: {name.replace("_"," ").title()}',loc='left',fontweight='bold')
            if name=='noise':ax.set_xticks([0,.25,.5,1.],[0,.25,.5,1.])
    handles=[plt.Line2D([],[],color=COLORS[m],marker='o',label=LABELS[m]) for m in COLORS]
    fig.legend(handles=handles,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.02));fig.tight_layout(h_pad=2);save(fig,'robustness_frontiers')

def conflict_class():
    d=pd.read_csv(AN/'fold_subgroups.csv');c=pd.read_csv(AN/'class_recall.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,6.8),gridspec_kw={'width_ratios':[.85,1.15]})
    rng=np.random.default_rng(2026)
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0]
        for yi,stratum in enumerate(['agree','conflict']):
            q=d[(d.dataset==ds)&(d.stratum==stratum)].pivot(index='fold',columns='model',values='macro_f1');delta=q['pad']-q['mtlopt']
            y=1-yi;ax.scatter(delta,np.full(len(delta),y)+rng.uniform(-.06,.06,len(delta)),s=17,color='#90A4AE',alpha=.8)
            m,lo,hi=mean_ci(delta);ax.plot([lo,hi],[y,y],color='#7A5195',lw=2);ax.scatter(m,y,s=45,color='#7A5195',zorder=3)
        ax.axvline(0,color='black',lw=.7,ls='--');ax.set_yticks([1,0],['Agreement','Conflict']);ax.set_xlabel('PAD − MTLopt macro-F1');ax.set_title(f'{ds}: paired stratified effects',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
        ax=axes[row,1];q=c[c.dataset==ds]
        for i,cls in enumerate(['Neutral','Positive','Negative']):
            h=q[q['class']==cls].set_index('model');a=h.loc['mtlopt','recall'];b=h.loc['pad','recall']
            ax.plot([a,b],[i,i],color='#B0BEC5',lw=2);ax.scatter(a,i,s=45,facecolor='white',edgecolor=COLORS['mtlopt'],lw=1.5);ax.scatter(b,i,s=48,color=COLORS['pad'])
            ax.text(max(a,b)+.015,i,f'{b-a:+.3f}',va='center',fontsize=7,color='#455A64')
        ax.set_yticks(range(3),['Neutral','Positive','Negative']);ax.set_xlim(0,1.08);ax.set_xlabel('Pooled class recall');ax.set_title(f'{ds}: minority and majority classes',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18)
    fig.tight_layout(h_pad=2);save(fig,'conflict_class')

def calibration_risk():
    r=pd.read_csv(AN/'reliability.csv');c=pd.read_csv(AN/'risk_curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,6.8))
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0];ax.plot([0,1],[0,1],ls='--',color='#78909C',lw=1,label='Perfect calibration')
        for model in ['early','ds','mtlopt','pad']:
            q=r[(r.dataset==ds)&(r.model==model)];size=18+65*q['count']/q['count'].max()
            ax.plot(q.confidence,q.accuracy,color=COLORS[model],lw=1.2,alpha=.8)
            ax.scatter(q.confidence,q.accuracy,s=size,color=COLORS[model],alpha=.75,label=LABELS[model],edgecolor='white',lw=.4)
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_xlabel('Mean predicted confidence');ax.set_ylabel('Observed accuracy');ax.set_title(f'{ds}: temperature-scaled reliability',loc='left',fontweight='bold');ax.grid(alpha=.15)
        ax=axes[row,1]
        for model in ['early','ds','mtlopt','pad']:
            q=c[(c.dataset==ds)&(c.model==model)];ax.plot(q.coverage,q.risk,color=COLORS[model],lw=1.5,label=LABELS[model])
            q80=q.iloc[(q.coverage-.8).abs().argmin()];ax.scatter(q80.coverage,q80.risk,s=25,color=COLORS[model])
        ax.set_xlim(.1,1);ax.set_xlabel('Coverage (retained fraction)');ax.set_ylabel('Selective classification error');ax.set_title(f'{ds}: risk–coverage',loc='left',fontweight='bold');ax.grid(alpha=.18)
    handles=[plt.Line2D([],[],color=COLORS[m],marker='o',label=LABELS[m]) for m in COLORS]
    fig.legend(handles=handles,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.02));fig.tight_layout(h_pad=2);save(fig,'calibration_risk')

def xy_simplex(p):
    p0,p1,p2=p;return np.array([p2+.5*p0,np.sqrt(3)/2*p0])
def simplex_migration():
    d=pd.read_csv(AN/'simplex.csv');fig,axes=plt.subplots(2,2,figsize=(10,6.4),gridspec_kw={'width_ratios':[1,1.25]})
    tri=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2],[0,0]])
    for row,ds in enumerate(['Single','Multiple']):
        ax=axes[row,0];ax.plot(tri[:,0],tri[:,1],color='#546E7A',lw=1)
        for frac in [.25,.5,.75]:
            a=xy_simplex((frac,0,1-frac));b=xy_simplex((frac,1-frac,0));ax.plot([a[0],b[0]],[a[1],b[1]],color='#ECEFF1',lw=.7)
        ax.text(-.03,-.045,'Positive',ha='center',fontweight='bold',color=CLASS[1]);ax.text(1.03,-.045,'Negative',ha='center',fontweight='bold',color=CLASS[2]);ax.text(.5,.91,'Neutral',ha='center',fontweight='bold',color=CLASS[0])
        zoom=axes[row,1];points=[]
        for stratum,marker in [('agree','o'),('conflict','^')]:
            q=d[(d.dataset==ds)&(d.stratum==stratum)].set_index('condition');start=xy_simplex(q.loc['clean',['p0','p1','p2']].values.astype(float));points.append(start)
            for target in [ax,zoom]:target.scatter(*start,s=48,marker=marker,color='#263238',zorder=4)
            for condition,color,label in [('missing_text_100','#4776B4','No text'),('missing_image_100','#D55E00','No image')]:
                end=xy_simplex(q.loc[condition,['p0','p1','p2']].values.astype(float));points.append(end);v=end-start
                for target in [ax,zoom]:
                    target.arrow(*start,*v,width=.0008 if target is ax else .00015,head_width=.018 if target is ax else .0035,head_length=.018 if target is ax else .0035,length_includes_head=True,color=color,alpha=.85)
                    target.scatter(*end,s=38,marker=marker,color=color,edgecolor='white',lw=.4,zorder=4)
                zoom.annotate(label,end,xytext=(5,3),textcoords='offset points',fontsize=7,color=color)
        ax.set_title(f'{ds}: full probability simplex',fontweight='bold',loc='left');ax.set_xlim(-.12,1.12);ax.set_ylim(-.10,.98);ax.set_aspect('equal');ax.axis('off')
        points=np.array(points);center=points.mean(0);span=np.maximum(points.max(0)-points.min(0),.025)*.72
        zoom.set_xlim(points[:,0].min()-span[0],points[:,0].max()+span[0]);zoom.set_ylim(points[:,1].min()-span[1],points[:,1].max()+span[1])
        zoom.set_title(f'{ds}: local migration (not rescaled probabilities)',fontweight='bold',loc='left');zoom.set_xlabel('Barycentric x');zoom.set_ylabel('Barycentric y');zoom.grid(alpha=.18)
        zoom.scatter([],[],marker='o',color='#263238',label='Clean / agreement');zoom.scatter([],[],marker='^',color='#263238',label='Clean / conflict')
    handles=[plt.Line2D([],[],color='#263238',marker='o',label='Agreement'),plt.Line2D([],[],color='#263238',marker='^',label='Conflict'),plt.Line2D([],[],color='#4776B4',label='No text'),plt.Line2D([],[],color='#D55E00',label='No image')]
    fig.legend(handles=handles,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.02));fig.tight_layout(h_pad=2);save(fig,'simplex_migration')

def efficiency():
    frames=[]
    for ds in ['Single','Multiple']:
        t=pd.read_csv(AN/f'{ds.lower()}_timings.csv').groupby('model').agg({'train_seconds':'mean','inference_ms_per_sample':'mean'}).reset_index();t['dataset']=ds
        f=pd.read_csv(AN/'main_fold_metrics.csv');f=f[f.dataset==ds].groupby('model').macro_f1.mean();t['macro_f1']=t.model.map(f);frames.append(t)
    d=pd.concat(frames);fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,ds in zip(axes,['Single','Multiple']):
        q=d[d.dataset==ds]
        for _,r in q.iterrows():
            ax.scatter(r.train_seconds,r.macro_f1,s=45+200*r.inference_ms_per_sample/r.inference_ms_per_sample.max() if False else 60,color=COLORS.get(r.model,'#78909C'),alpha=.85)
            ax.annotate(LABELS.get(r.model,r.model),(r.train_seconds,r.macro_f1),xytext=(4,4),textcoords='offset points',fontsize=7)
        ax.set_xlabel('Mean training time per fold (s)');ax.set_ylabel('Clean macro-F1');ax.set_title(ds,fontweight='bold',loc='left');ax.grid(alpha=.18)
    fig.suptitle('Training cost and clean-input discrimination (marker annotations identify models)',y=1.02,fontsize=10);fig.tight_layout();save(fig,'efficiency_frontier')

def training_dynamics():
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for ax,fold in zip(axes,[1,2,3]):
        for model in ['mtlopt','pad']:
            import json
            h=json.loads((ROOT/f'experiment/results/single_full_history_{model}_fold{fold}.json').read_text())
            hist=h['history'];x=[z['epoch'] for z in hist];y=[z['val_macro_f1'] for z in hist]
            ax.plot(x,y,color=COLORS[model],lw=1.3,label=LABELS[model]);ax.scatter(h['best_epoch'],h['best_val_macro_f1'],s=35,color=COLORS[model],zorder=3)
        ax.set_title(f'Single fold {fold}',loc='left',fontweight='bold');ax.set_xlabel('Epoch');ax.set_ylabel('Validation macro-F1');ax.grid(alpha=.18)
    axes[0].legend();fig.tight_layout();save(fig,'training_dynamics')

def hyperparameter_landscape():
    import json
    h=json.loads((ROOT/'experiment/results/hparam_folds23.json').read_text())
    d=pd.DataFrame([{'kind':z['kind'],'aux':z['aw'],'distill':z['dw'],'fold':z['fold'],'val_f1':z['val']['macro_f1']} for z in h])
    fig,axes=plt.subplots(1,4,figsize=(12,3.3),sharey=True)
    for ax,(kind,dw) in zip(axes,[('mtl',0.),('pad',.1),('pad',.2),('pad',.4)]):
        q=d[(d.kind==kind)&(d.distill==dw)]
        for fold,g in q.groupby('fold'):
            g=g.sort_values('aux');ax.plot(g.aux,g.val_f1,marker='o',ms=3,lw=1,label=f'Fold {fold}')
        mean=q.groupby('aux').val_f1.mean();ax.plot(mean.index,mean.values,color='black',lw=2,label='Mean')
        ax.set_title(('MTL' if kind=='mtl' else 'PAD')+f', γ={dw:g}',fontweight='bold');ax.set_xlabel('Auxiliary weight λ');ax.grid(alpha=.18)
    axes[0].set_ylabel('Validation macro-F1');axes[-1].legend(fontsize=7);fig.tight_layout();save(fig,'hyperparameter_landscape')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-only',action='store_true');args=ap.parse_args();label_flow()
    if args.data_only:return
    paired_folds();robustness();conflict_class();calibration_risk();simplex_migration();efficiency();training_dynamics();hyperparameter_landscape()
    print('Wrote vector figures to',OUT)
if __name__=='__main__':main()
