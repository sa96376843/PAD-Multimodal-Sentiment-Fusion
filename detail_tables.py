"""Rebuild or check seven tables from archived observations."""
from pathlib import Path
from statistics import mean,median,stdev
import csv,json,sys
base=Path(__file__).resolve().parent
root=base if (base/'analysis').is_dir() else next(base.parent.glob('*LaTeX*/PAD_reproducibility'))
A=root/'analysis'
R=root/'experiment/results'
T=base/'paper/tables'
def csvdata(f):
    with f.open(encoding='utf8') as h:return list(csv.DictReader(h))
def js(f):return json.loads(f.read_text(encoding='utf8'))
def row(*x):return ' & '.join(map(str,x))+r' \\'
ds=['Single','Multiple']
up=r'\,$\uparrow$'
dn=r'\,$\downarrow$'
def group(k,n,names=ds):
    return row(*(['']*k),*[r'\multicolumn{'+str(n)+'}{c}{'+d+'}' for d in names])+'\n'+r'\cmidrule(lr){%d-%d}\cmidrule(lr){%d-%d}'%(k+1,k+n,k+n+1,k+n+n)+'\n'
def table(fn,lab,cap,cols,header,rows,note,sep=5,size='footnotesize'):
    s='\n'.join([(r'\begin{table}[!hbp]' if fn in ['projection','stage_cost'] else r'\begin{table}[!htbp]'),r'\centering','\\'+size,r'\caption{'+cap+'}',r'\label{tab:'+lab+'}',r'\setlength{\tabcolsep}{'+str(sep)+r'pt}\renewcommand{\arraystretch}{1.09}',r'\begin{tabular}{@{}'+cols+r'@{}}',r'\toprule',header,r'\midrule',*rows,r'\bottomrule',r'\end{tabular}',r'\par\smallskip\begin{minipage}{\linewidth}\scriptsize '+note+r'\end{minipage}',r'\end{table}',''])
    f=T/(fn+'.tex')
    if '--check' in sys.argv:assert f.read_text(encoding='utf8')==s,fn
    else:f.write_text(s,encoding='utf8')
    print(fn,len(rows))
def pm(v):return r'%.4f $\pm$ %.4f'%(mean(v),stdev(v))
grid={}
for x in js(R/'hparam_folds23.json'):
    key=x['aw'],x['dw']
    assert x['fold'] not in grid.setdefault(key,{})
    grid[key][x['fold']]=x['val']['macro_f1']
assert len(grid)==13 and all(set(v)=={2,3} for v in grid.values())
assert max(grid,key=lambda k:mean(grid[k].values()))==(.5,.4)
def entry(a,g):
    if (a,g) not in grid:return '---'
    s=pm(list(grid[a,g].values()))
    assert ('%.2f & %.2f & '%(a,g)+s.replace(r' $\pm$ ',' & ')) in (T/'hparam_supp.tex').read_text(encoding='utf8')
    return r'\textbf{'+s+'}' if a==.5 and g in [0,.4] else s
gs=[0,.1,.2,.4]
table('development_grid','development',r'Validation macro-F1 $\uparrow$ on Single folds 2 and 3 by hard auxiliary weight $\lambda$ and distillation weight $\gamma$.','ccccc',row(r'$\lambda$',*[r'$\gamma=%.2f$'%g for g in gs]),[row('%.2f'%a,*[entry(a,g) for g in gs]) for a in [.35,.5,.7,1]],r'Values are means $\pm$ sample SD. A dash marks an untested pair. Bold entries identify MTLopt and PAD. $\uparrow$ Higher is better.',7)
history={d:[js(R/f'{d.lower()}_full_history_pad_fold{f}.json') for f in range(1,11)] for d in ds}
cost=js(A/'reviewer/cost_audit.json')
rows=[]
for key,title,target,slug in [('teacher_text','Text teacher','Text','teacher_text'),('teacher_image','Image teacher','Image','teacher_image'),('','Fusion student','Post','student')]:
    vals=[]
    for d in ds:
        v=[x[key] if key else x for x in history[d]]
        ep=[x['best_epoch'] for x in v]
        vals.extend([f'{median(ep):g} [{min(ep)}--{max(ep)}]','%.4f'%mean(x['best_val_macro_f1'] for x in v),'%.2f'%cost[d.lower()+'_'+slug+'_seconds_mean']])
    rows.append(row(title,target,*vals))
total=lambda d:'%.2f'%sum(cost[d+'_'+q+'_seconds_mean'] for q in ['teacher_text','teacher_image','student'])
rows.append(r'\addlinespace[2pt]'+row('Total training','---','---','---',total('single'),'---','---',total('multiple')))
table('stage_cost','stage-cost','PAD checkpoints and training time by stage across ten folds.', 'llcccccc',group(2,3)+row('Stage','Target',*(['Epoch','Val. F1'+up,'Time (s)'+dn]*2)),rows,r'Epoch is the median selected epoch [range]. Validation macro-F1 is averaged within each target. Time is the mean per fold in separate timing runs on two CPU threads, excluding feature extraction. $\uparrow$ Higher is better. $\downarrow$ Lower is better.',4.3)
pca=csvdata(R/'reviewer_posthoc/single_pca_sensitivity_complete.csv')
rows=[]
for w in [128,256,512]:
    vals=[];av=[]
    for m in ['mtlopt','pad']:
        q=sorted((x for x in pca if int(x['dtxt'])==w and x['model']==m),key=lambda x:int(x['fold']))
        assert [int(x['fold']) for x in q]==[2,3] and all(int(x['dimg'])==w//2 for x in q)
        v=[float(x['macro_f1']) for x in q]
        av.append(mean(v));vals.extend([*(f'{a:.4f}' for a in v),pm(v)])
    rows.append(row(f'{w}/{w//2}',*vals,'$%+.4f$'%(av[1]-av[0])))
table('projection','projection',r'Post hoc sensitivity to PCA width on Single. Both views change dimension together.','lccccccc',r'& \multicolumn{3}{c}{MTLopt} & \multicolumn{3}{c}{PAD} & \\'+ '\n'+r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}'+'\n'+row('Text/image',*(['Fold 2'+up,'Fold 3'+up,r'Mean $\pm$ SD'+up]*2),r'$\Delta$'),rows,r'Entries are test macro-F1 on two development folds. $\Delta$ is the mean difference (PAD minus MTLopt) before rounding. The 256/128 row uses the original results. $\uparrow$ Higher is better.',4.5)
c=csvdata(A/'reviewer/privileged_control_pairwise.csv')
rows=[]
for l,r,desc in [('pad','direct_only','PAD vs. Direct-only'),('mtlopt','direct_only','MTLopt vs. Direct-only'),('pad_noaux','direct_only','PAD-noAux vs. Direct-only'),('pad','mtlopt','PAD vs. MTLopt'),('pad','soft_permuted','PAD vs. Soft-permuted'),('pad','all_privileged_permuted','PAD vs. All-privileged permuted')]:
    vals=[]
    for d in ds:
        x,=[v for v in c if (v['left'],v['right'],v['dataset'])==(l,r,d)]
        vals.extend(['$%+.4f$'%float(x['delta']),'$[%+.4f,%+.4f]$'%(float(x['ci_low']),float(x['ci_high'])),'%.4f'%float(x['p_holm'])])
    rows.append(row(desc,*vals))
table('controls_paired','controls-paired',r'Post hoc contrasts in macro-F1 across the same ten test folds. Positive differences favor the first model.', 'lcccccc',group(1,3)+row('Comparison',*([r'$\Delta$',r'95\% CI',r'$p_{\mathrm{Holm}}$']*2)),rows,r'$\Delta$ is the mean paired difference. Intervals use the paired $t$ distribution without adjustment. The six tests in each dataset form one Holm family, separate from the eleven clean baseline comparisons.',3.4)

rob=csvdata(A/'robustness_metrics.csv')
arch=csvdata(A/'reviewer/robustness_complete_all_baselines.csv')
models=['early','gated','ds','lcef','mtlopt','pad']
conds=['clean']+[f'missing_{m}_{k}' for m in ['text','image'] for k in [25,50,75,100]]+[f'noise_{k}' for k in [25,50,100]]
rows=[]
for j,cond in enumerate(conds):
    label='Clean' if not j else (('Text ' if j<=4 else 'Image ')+cond.split('_')[-1]+r'\%' if j<9 else 'Noise %.2f'%(int(cond.split('_')[-1])/100))
    vals=[]
    for d in ds:
        for m in models:
            q=[x for x in rob if (x['dataset'],x['condition'],x['model'])==(d,cond,m)]
            assert sorted(int(x['fold']) for x in q)==list(range(1,11))
            score=mean(float(x['macro_f1']) for x in q)
            ref,=[x for x in arch if (x['dataset'],x['condition'],x['model'])==(d,cond,m)]
            assert abs(float(ref['mean'])-score)<1e-8
            vals.append(f'{score:.3f}')
    rows.append((r'\addlinespace[3pt]' if j in [1,5,9] else '')+row(label,*vals))
table('robustness_table','robustness',r'Mean test macro-F1 over ten folds for all six fusion models under the same input perturbations.', 'l'+'c'*12,group(1,6)+row('Condition',*([m+up for m in ['Early','Gated','D--S','LCEF','MTLopt','PAD']]*2)),rows,r'Text and image percentages are the probabilities of masking the indicated view. Noise is the Gaussian standard deviation in whitened PCA coordinates. Temperatures remain fixed at clean validation values. $\uparrow$ Higher is better.',3.2,'footnotesize')
coverage=csvdata(A/'risk_curves.csv')
raw=csvdata(R/'single_full_metrics.csv')+csvdata(R/'multiple_full_metrics.csv')
rows=[]
for d in ds:
    for m,l in [('early','Early'),('ds','D--S'),('mtlopt','MTLopt'),('pad','PAD')]:
        vals=[]
        for key in ['nll','ece']:
            for cal in ['raw','ts']:
                q=[float(x[key]) for x in raw if (x['dataset'].lower(),x['model'],x['calibration'])==(d.lower(),m,cal)]
                assert len(q)==10,(d,m,cal,len(q))
                vals.append(f'{mean(q):.3f}')
        for pct in [.5,.8,1.]:
            x,=[v for v in coverage if v['dataset']==d and v['model']==m and abs(float(v['coverage'])-pct)<1e-8]
            vals.append('%.3f'%float(x['risk']))
        rows.append((r'\addlinespace[3pt]' if len(rows)==4 else '')+row(d,l,*vals))
table('calibration_table','calibration',r'Calibration and selective error at three coverage levels. Each model uses a temperature fitted on its clean validation fold.', 'llccccccc',r'& & \multicolumn{2}{c}{NLL} & \multicolumn{2}{c}{ECE} & \multicolumn{3}{c}{Selective error by coverage} \\'+'\n'+r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}'+'\n'+row('Data','Model',*[x+dn for x in ['Raw','Scaled','Raw','Scaled','50\\%','80\\%','100\\%']]),rows,r'NLL and 15-bin ECE are fold means. Selective error uses pooled predictions ranked by calibrated confidence. At 100\% coverage it is the error rate over all posts. $\downarrow$ Lower is better.',6.2)


# Rearrange the same columns from the two dataset blocks to matched rows.
priv={}
for line in (base/'control_source.tex' if (base/'control_source.tex').exists() else T/'privileged_controls.tex').read_text(encoding='utf8').splitlines():
    if line.startswith(('Single &','Multiple &')):
        d,name,v,delta=line.removesuffix(r' \\').split(' & ')
        priv[d,name]=(v,delta)
assert len(priv)==12
table('controls_by_dataset','privileged-controls',r'Post hoc controls with the same student architecture and test folds.', 'lcccc',group(1,2)+row('Training signals',*([r'Macro-F1'+up,r'$\Delta$ from Direct-only']*2)),[row(n,*priv['Single',n],*priv['Multiple',n]) for d,n in priv if d=='Single'],r'Macro-F1 is the mean $\pm$ sample SD over ten folds. Differences use unrounded scores. Only view labels are shuffled in the permutation controls. $\uparrow$ Higher is better.',6)


