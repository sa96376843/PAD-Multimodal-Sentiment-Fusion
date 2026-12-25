"""Figure 3. Run next to plot.py using the archived analysis and fair_repo."""
from plot import ROOT,AN,OUT,plt,np,pd,palette,mean_ci
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
W,H=466,458
ink='#203C31'
sets=['Single','Multiple']
colors=['#396E49','#724596']
fills=[palette[2],palette[6]]
styles=[dict(color=colors[i],marker=['s','o'][i],ms=3.8,mfc=['white',colors[1]][i],mec=colors[i],mew=.95,ls=['-','--'][i],lw=1.35) for i in range(2)]
plt.rcParams.update({'font.size':7.8,'axes.labelsize':8.1,'axes.labelpad':2,'axes.edgecolor':'#53665D','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2.2,'ytick.major.size':2.2,'axes.linewidth':.6})
fig=plt.figure(figsize=(W/72,H/72))
def put(x,y,s,**kw):
    fig.text(x/W,1-y/H,s,va='center',**kw)
def line(x,x2,y):
    fig.add_artist(Line2D([x/W,x2/W],[1-y/H]*2,transform=fig.transFigure,color='#BBCFC2',lw=.65))
line(2,158,7);line(308,464,7)
fig.legend(handles=[Line2D([],[],label=ds,**styles[i]) for i,ds in enumerate(sets)],loc='center',bbox_to_anchor=(.5,1-7/H),ncol=2,columnspacing=1.7,handlelength=2.5,handletextpad=.6,fontsize=8.6)
def panel(k,title,left=34,right=10,grid='y'):
    r,c=divmod(k,3);x=2+c*157;y=[24,136,248,360][r]
    put(x,y,chr(97+k),fontsize=11,fontweight='bold')
    put(x+13,y+.3,title,fontsize=9,fontweight='bold')
    a=fig.add_axes([(x+left)/W,(H-y-75)/H,(148-left-right)/W,63/H])
    a.set_axisbelow(True)
    if grid:a.grid(axis=grid,lw=.5,color='#D8E2DB')
    return a
for y in (125,237,349):line(2,464,y)
def get(name):return pd.read_csv(AN/(name+'.csv'))
def sub(frame,i):return frame[frame.dataset==sets[i]]
classes=['Neutral','Positive','Negative']
cmap=LinearSegmentedColormap.from_list('row share',[palette[0],palette[2],palette[4],palette[9]])
for i,ds in enumerate(sets):
    raw=pd.read_csv(ROOT/f'fair_repo/fair_multimodal_sentiment-main/data/mvsa_{ds.lower()}/valid_pairlist.txt',header=None,names=['id','post','text','image'])
    counts=pd.crosstab(raw.text,raw.image).values
    ref=sub(get('reviewer/label_conditional_counts'),i).pivot(index='text_label',columns='image_label',values='n').values
    assert np.array_equal(counts,ref) and counts.sum()==[4511,17025][i]
    a=panel(i,f'{ds} labels',45,3,None)
    share=counts/counts.sum(1,keepdims=True)
    a.imshow(share,cmap=cmap,vmin=0,vmax=1,aspect='auto',interpolation='none')
    for n in [.5,1.5]:
        a.axhline(n,color='white',lw=1.3);a.axvline(n,color='white',lw=1.3)
    for (r,c),v in np.ndenumerate(counts):
        a.text(c,r,str(v),ha='center',va='center',color='white' if share[r,c]>.56 else ink,fontsize=8.5,fontweight='bold' if r==c else 'normal')
    a.set_xticks(range(3),classes,fontsize=7.4);a.set_yticks(range(3),classes)
    a.tick_params(length=0,pad=3);a.set_ylabel('Text');a.set_xlabel('Image')
    for s in a.spines.values():s.set_visible(False)
a=panel(2,'Clean fold differences',43,4)
a.axhline(0,lw=.8,color='#75867C')
clean=get('main_fold_metrics');pw=get('robust_pairwise')
for i in range(2):
    d=sub(clean,i);d=d[d.model.isin(['pad','mtlopt'])]
    assert set(d.calibration)=={'ts'}
    p=d.pivot(index='fold',columns='model',values='macro_f1')
    diff=p['pad']-p['mtlopt']
    assert list(diff.index)==list(range(1,11))
    assert np.allclose(mean_ci(diff),sub(pw,i).set_index('condition').loc['clean',['delta','ci_low','ci_high']].astype(float))
    xx=p.index+(i-.5)*.39
    a.vlines(xx,0,diff,color=colors[i],lw=.95)
    a.plot(xx,diff,**{**styles[i],'ls':'none','ms':3.1})
a.set(xlim=(.4,10.6),ylim=(-.055,.055),xticks=range(1,11),yticks=[-.04,0,.04],xlabel='Test fold',ylabel='Macro-F1 difference')
a.set_yticklabels(['−0.04','0','0.04'])
rob=get('robustness_metrics')
for j,(name,title,xlab) in enumerate([('missing_text','Missing text','Text missing (%)'),('missing_image','Missing images','Images missing (%)'),('noise','Feature noise','Noise SD (PCA units)')]):
    a=panel(j+3,title,32,8)
    vals=[0,25,50,75,100] if j<2 else [0,25,50,100]
    xx=np.array(vals)/(100 if j==2 else 1)
    for i in range(2):
        d=sub(rob,i);d=d[d.model=='pad']
        stats=[]
        for v in vals:
            cond='clean' if not v else f'{name}_{v}'
            q=d[d.condition==cond]
            assert sorted(q.fold)==list(range(1,11))
            stats.append(mean_ci(q.macro_f1))
        m,lo,hi=np.array(stats).T
        assert min(lo)>.35 and max(hi)<.65
        a.fill_between(xx,lo,hi,color=fills[i],lw=0,alpha=.8)
        a.plot(xx,m,**styles[i])
    a.set(ylim=(.35,.65),yticks=[.4,.5,.6],ylabel='PAD macro-F1',xlabel=xlab)
    a.set_xticks(xx,['0','0.25','0.5','1'] if j==2 else vals)
controls=get('reviewer/privileged_control_pairwise')
grp=get('reviewer/subgroup_pairwise');cl=get('reviewer/class_pairwise')
for j,(title,labs) in enumerate([('Training controls',['Direct only','Soft perm.','All perm.']),('Label agreement',['All pairs','Agree','Conflict']),('Class performance',classes)]):
    a=panel(6+j,title,43,6,'x')
    a.axvline(0,color='#62766A',lw=.85)
    for i in range(2):
        if j==0:
            t=sub(controls,i);t=t[t.left=='pad'].set_index('right').loc[['direct_only','soft_permuted','all_privileged_permuted']]
        elif j==1:
            t=pd.concat([sub(pw,i).set_index('condition').loc[['clean']],sub(grp,i).set_index('stratum').loc[['agree','conflict']]])
        else:t=sub(cl,i).set_index('class').loc[classes].rename(columns={'delta_f1':'delta'})
        m,lo,hi=t[['delta','ci_low','ci_high']].values.T
        assert (lo>-.05).all() and (hi<.05).all()
        y=np.arange(2,-1,-1)+(.5-i)*.35
        a.errorbar(m,y,xerr=[m-lo,hi-m],capsize=2,elinewidth=1.1,**{**styles[i],'ls':'none'})
    a.set_yticks([2,1,0],labs);a.tick_params(axis='y',length=0,pad=3)
    a.set_xticks([-.04,0,.04],['−0.04','0','0.04'])
    a.set(xlim=(-.05,.05),ylim=(-.5,2.5),xlabel='Class F1 difference' if j==2 else 'Macro-F1 difference')
a=panel(9,'PAD reliability',32,8)
b=panel(10,'PAD selective risk',32,8)
c=panel(11,'Text loss under conflict',43,3)
a.plot([.3,1],[.3,1],lw=.9,ls=':',color='#616D69')
c.axhline(0,color='#75867C',lw=.85)
for i in range(2):
    r=sub(get('reliability'),i).query("model=='pad'").sort_values('bin')
    assert len(r)==7 and r['count'].sum()==[4511,17025][i]
    a.plot(r.confidence,r.accuracy,**styles[i])
    q=sub(get('risk_curves'),i).query("model=='pad'").sort_values('coverage')
    assert np.allclose(q.coverage,np.arange(10,101)/100)
    b.plot(q.coverage,q.risk,markevery=[0,30,50,70,90],**styles[i])
    t=sub(get('simplex'),i).query("stratum=='conflict'").set_index('condition')[['p0','p1','p2']]
    v=(t.loc['missing_text_100']-t.loc['clean']).values
    assert abs(v.sum())<1e-6 and np.max(abs(v))<.1
    xx=np.arange(3)+(i-.5)*.29
    c.bar(xx,v,width=.25,facecolor=fills[i],edgecolor=colors[i],lw=.75,hatch='///' if i else None)
    c.plot(xx,v,**{**styles[i],'ls':'none','ms':3.3})
a.set(xlim=(.3,1),ylim=(.3,1),xticks=[.4,.6,.8,1],yticks=[.4,.6,.8,1],xlabel='Mean confidence',ylabel='Accuracy')
b.set(xlim=(.08,1.02),ylim=(0,.46),xticks=[.1,.4,.6,.8,1],yticks=[0,.2,.4],xlabel='Coverage',ylabel='Selective error')
c.set(ylim=(-.11,.11),yticks=[-.1,0,.1],xlabel='Sentiment class',ylabel='Probability change')
c.set_yticklabels(['−0.1','0','0.1'])
c.set_xticks(range(3),classes,fontsize=7.4)
fig.savefig(OUT/'combined_results.pdf',metadata={'CreationDate':None})
fig.savefig(OUT/'combined_results.png',dpi=450)
plt.close(fig)

