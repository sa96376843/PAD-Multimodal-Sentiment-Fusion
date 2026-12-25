"""Rebuild the seven thematic PAD figures from the distributed tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from fontTools import subset
if hasattr(subset.Options,'_drop_tables_default'):
    subset.Options._drop_tables_default=list(subset.Options._drop_tables_default)+['VDMX','hdmx','GPOS','GSUB','GDEF','BASE','JSTF','MATH']
base=Path(__file__).resolve().parent
# Use a standalone archive next to this script, or the original PAD checkout.
checkout=(base/'analysis').is_dir()
data=base/'analysis' if checkout else base/'data'
out=base/'paper/figures' if checkout else base/'output'
out.mkdir(exist_ok=True,parents=True)
palette=['#F7FBF5','#E1F0E4','#C7E0D1','#9DC499','#5E8F6A','#A7B688','#DCC6EA','#A987C9','#B7C5A7','#2F4F3A','#6B7280']
sets=['Single','Multiple']
classes=['Neutral','Positive','Negative']
colors=['#396E49','#724596']
fills=[palette[2],palette[6]]
ink='#203C31'
grid='#D6E2DA'
zero='#62766A'
nobs=[4511,17025]
styles=[dict(color=colors[i],marker=['s','o'][i],ms=4.4,mfc=['white',colors[1]][i],mec=colors[i],mew=1,ls=['-','--'][i],lw=1.45) for i in range(2)]
plt.rcParams.update({'font.family':'Arial','font.size':8.7,'axes.labelsize':9,'axes.labelpad':2.2,'axes.edgecolor':'#53665D','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2.4,'ytick.major.size':2.4,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'legend.frameon':False})
W=466
def get(n,i=None):
    d=pd.read_csv(data/(n+'.csv'))
    return d if i is None else d[d.dataset==sets[i]]
def ci(x):
    m=np.mean(x);half=t.ppf(.975,9)*np.std(x,ddof=1)/np.sqrt(10)
    return np.array([m,m-half,m+half])
def new(h=132,legend=False,points=False):
    global fig,H,top
    H=h
    top=25 if legend else 8
    fig=plt.figure(figsize=(W/72,H/72))
    if legend:
        handles=[Line2D([],[],label=ds,**{**styles[i],**({'ls':'none'} if points else {})}) for i,ds in enumerate(sets)]
        fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,1-7/H),ncol=2,columnspacing=1.8,handlelength=1 if points else 2.5,handletextpad=.6,fontsize=8.8)
def txt(x,y,s,**kw):fig.text(x/W,1-y/H,s,va='center',**kw)
def panel(i,title,n=2,left=39,right=11,bottom=28,axis='y',width=W):
    step=(width+12)/n; x=i*step
    txt(x+2,top,chr(97+i),fontsize=11,fontweight='bold')
    txt(x+16,top+.1,title,fontsize=9.7,fontweight='bold')
    ax=fig.add_axes([(x+left)/W,bottom/H,(step-12-left-right)/W,(H-top-bottom-12)/H])
    ax.set_axisbelow(True)
    if axis:ax.grid(axis=axis,color=grid,lw=.56)
    return ax
def save(n):
    fig.canvas.draw()
    rend=fig.canvas.get_renderer()
    for obj in fig.findobj(matplotlib.text.Text):
        if not obj.get_visible() or not obj.get_text():continue
        r=obj.get_window_extent(rend)
        if r.width==0 or r.height==0:continue
        assert min(r.x0,r.y0,fig.bbox.width-r.x1,fig.bbox.height-r.y1)>-1,(n,obj.get_text(),r)
    fig.savefig(out/(n+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(out/(n+'.png'),dpi=450)
    plt.close(fig)
    print(n)
new(134)
cmap=LinearSegmentedColormap.from_list('row share',[palette[0],palette[2],palette[4],palette[9]])
for i,ds in enumerate(sets):
    labels=(base/'fair_repo/fair_multimodal_sentiment-main/data'/('mvsa_'+ds.lower())/'valid_pairlist.txt') if checkout else data/(ds.lower()+'.txt')
    raw=pd.read_csv(labels,header=None,names=['id','post','text','image'])
    counts=pd.crosstab(raw.text,raw.image).values
    ref=get('reviewer/label_conditional_counts',i).pivot(index='text_label',columns='image_label',values='n').values
    assert np.array_equal(counts,ref) and counts.sum()==nobs[i]
    a=panel(i,'MVSA-'+ds+'  (n = '+format(nobs[i],',')+')',left=50,right=4,axis=None,width=412)
    share=counts/counts.sum(1,keepdims=True)
    for (r,c),v in np.ndenumerate(counts):
        a.add_patch(Rectangle((c-.5,r-.5),1,1,fc=cmap(share[r,c]),ec='white',lw=1.15))
        a.text(c,r,f'{v:,}',ha='center',va='center',color='white' if share[r,c]>.57 else ink,fontsize=9.5,fontweight='bold' if r==c else 'normal')
    a.set(xlim=(-.5,2.5),ylim=(2.5,-.5),xlabel='Image label',ylabel='Text label')
    a.set_xticks(range(3),classes);a.set_yticks(range(3),classes)
    a.tick_params(length=0,pad=3)
    for s in a.spines.values():s.set_visible(False)
cax=fig.add_axes([420/W,29/H,7/W,(H-50)/H])
cb=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cmap),cax=cax,ticks=[0,.5,1])
cb.solids.set_rasterized(False)
cb.set_label('Row fraction');cb.outline.set_visible(False)
save('Figure_3')
new(116)
for i,ds in enumerate(sets):
    d=get('main_fold_metrics',i).query("model in ('pad','mtlopt')")
    assert set(d.calibration)=={'ts'}
    p=d.pivot(index='fold',columns='model',values='macro_f1')
    diff=p['pad']-p['mtlopt']
    assert list(diff.index)==list(range(1,11)) and (diff>0).sum()==7
    assert np.allclose(ci(diff),get('robust_pairwise',i).set_index('condition').loc['clean',['delta','ci_low','ci_high']].astype(float))
    assert max(abs(diff))<.055
    a=panel(i,'MVSA-'+ds,left=42,right=5)
    txt(i*239+222,top,'Mean '+format(diff.mean(),'+.4f').replace('-','−'),ha='right',color=colors[i],fontsize=8.7)
    a.axhline(0,lw=.85,color=zero)
    a.vlines(p.index,0,diff,color=colors[i],lw=1.35)
    a.plot(p.index,diff,**{**styles[i],'ls':'none'})
    a.set(xlim=(.45,10.55),ylim=(-.055,.055),xticks=range(1,11),yticks=[-.04,0,.04],xlabel='Test fold',ylabel='Macro-F1 difference')
    a.set_yticklabels(['−0.04','0','0.04'])
save('Figure_4')
new(141,True)
for j,(name,title,xlab) in enumerate([('missing_text','Missing text','Text missing (%)'),('missing_image','Missing images','Images missing (%)'),('noise','Feature noise','Noise SD (PCA units)')]):
    a=panel(j,title,3,33,9)
    vals=[0,25,50,75,100] if j<2 else [0,25,50,100]
    xx=np.array(vals)/(100 if j==2 else 1)
    for i in range(2):
        d=get('robustness_metrics',i).query("model=='pad'")
        stats=[]
        for v in vals:
            cond='clean' if not v else f'{name}_{v}'
            q=d[d.condition==cond]
            assert sorted(q.fold)==list(range(1,11))
            stats.append(ci(q.macro_f1))
        m,lo,hi=np.array(stats).T
        assert min(lo)>.35 and max(hi)<.65
        a.fill_between(xx,lo,hi,color=fills[i],lw=0,alpha=.82)
        a.plot(xx,m,**styles[i])
    a.set(ylim=(.35,.65),yticks=[.4,.5,.6],ylabel='PAD macro-F1',xlabel=xlab)
    a.set_xticks(xx,['0','0.25','0.5','1'] if j==2 else vals)
save('Figure_5')
def forest(a,df,i,offset,lab,xlab,nums=False):
    m,lo,hi=df[['delta','ci_low','ci_high']].values.T
    assert (lo>-.05).all() and (hi<.05).all() and (lo<m).all() and (hi>m).all()
    y=np.arange(2,-1,-1)+offset
    a.errorbar(m,y,xerr=[m-lo,hi-m],capsize=2.4,elinewidth=1.2,**{**styles[i],'ls':'none'})
    a.set_yticks([2,1,0],lab);a.tick_params(axis='y',length=0,pad=4)
    a.set_xticks([-.04,0,.04],['−0.04','0','0.04'])
    a.set(xlim=(-.05,.05),ylim=(-.5,2.5),xlabel=xlab)
    if nums:
        for pos,value in zip(y,m):
            a.text(1.03,pos,format(value,'+.4f').replace('-','−'),va='center',transform=a.get_yaxis_transform(),fontsize=8.3,color=colors[i])
new(111)
for i,ds in enumerate(sets):
    a=panel(i,'MVSA-'+ds,left=66,right=37,axis='x')
    a.axvline(0,color=zero,lw=.85)
    u=get('reviewer/privileged_control_pairwise',i)
    assert (u.p_holm>.05).all() and len(u)==6
    u=u[u.left=='pad'].set_index('right').loc[['direct_only','soft_permuted','all_privileged_permuted']]
    forest(a,u,i,0,['Direct only','Soft permuted','All permuted'],'Macro-F1 difference',True)
save('Figure_6')
new(143,True,True)
for j,title in enumerate(['Label agreement','Sentiment class']):
    a=panel(j,title,left=48,right=10,axis='x')
    a.axvline(0,color=zero,lw=.85)
    for i in range(2):
        if j==0:
            u=pd.concat([get('robust_pairwise',i).set_index('condition').loc[['clean']],get('reviewer/subgroup_pairwise',i).set_index('stratum').loc[['agree','conflict']]])
        else:u=get('reviewer/class_pairwise',i).set_index('class').loc[classes].rename(columns={'delta_f1':'delta'})
        forest(a,u,i,(.5-i)*.35,classes if j else ['All pairs','Agree','Conflict'],'Class F1 difference' if j else 'Macro-F1 difference')
save('Figure_7')
new(153,True)
a=panel(0,'Reliability',left=34)
b=panel(1,'Selective risk',left=34)
a.plot([.3,1],[.3,1],lw=1.1,ls=':',color='#616D69')
for i in range(2):
    r=get('reliability',i).query("model=='pad'").sort_values('bin')
    assert len(r)==7 and r['count'].sum()==nobs[i]
    a.plot(r.confidence,r.accuracy,**styles[i])
    q=get('risk_curves',i).query("model=='pad'").sort_values('coverage')
    assert np.allclose(q.coverage,np.arange(10,101)/100)
    b.plot(q.coverage,q.risk,markevery=[0,30,50,70,90],**styles[i])
    assert r.accuracy.min()>=.3 and q.risk.max()<.46
a.set(xlim=(.30,1.02),ylim=(.30,1.02),xticks=[.4,.6,.8,1],yticks=[.4,.6,.8,1],xlabel='Mean confidence',ylabel='Accuracy')
b.set(xlim=(.08,1.02),ylim=(0,.46),xticks=[.1,.4,.6,.8,1],yticks=[0,.2,.4],xlabel='Coverage',ylabel='Selective error')
save('Figure_8')
new(135,True,True)
for j,cond in enumerate(['missing_text_100','missing_image_100']):
    c=panel(j,['Text removed','Image removed'][j],left=40,right=6,bottom=19)
    c.axhline(0,color=zero,lw=.85)
    for i in range(2):
        u=get('simplex',i).query("stratum=='conflict'").set_index('condition')
        assert (u.n==[1919,4426][i]).all()
        probs=u[['p0','p1','p2']]
        v=(probs.loc[cond]-probs.loc['clean']).values
        assert abs(v.sum())<1e-6 and np.max(abs(v))<.1
        xx=np.arange(3)+(i-.5)*.29
        c.bar(xx,v,width=.25,facecolor=fills[i],edgecolor=colors[i],lw=.85,hatch='///' if i else None)
        c.plot(xx,v,**{**styles[i],'ls':'none','ms':3.6})
    c.set(ylim=(-.11,.11),yticks=[-.1,0,.1],ylabel='Probability change')
    c.set_yticklabels(['−0.1','0','0.1'])
    c.set_xticks(range(3),classes)
save('Figure_9')

