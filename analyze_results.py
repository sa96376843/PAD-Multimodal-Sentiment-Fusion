"""Generate auditable statistics, LaTeX macros, and tables from experiment outputs."""
from pathlib import Path
import json, math, os
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, ttest_rel, wilcoxon
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score

ROOT=Path(os.environ.get('MVSA_WORK','/mnt/agents/work'))
RES=ROOT/'experiment/results'
PAPER=ROOT/'paper'
ANALYSIS=ROOT/'analysis'
for p in [PAPER/'tables',ANALYSIS]: p.mkdir(parents=True,exist_ok=True)
DATASETS={'Single':'single_full','Multiple':'multiple_full'}
LABELS={'text_lr':'Text LR','image_lr':'Image LR','text':'Text NN','image':'Image NN','early':'Early','late':'Late','gated':'Gated','ds':'D--S','mtl':'MTL','mtlopt':'MTLopt','lcef':'LCEF','pad':'PAD'}
ORDER=['text_lr','image_lr','text','image','early','late','gated','ds','mtl','mtlopt','lcef','pad']
COLORS={'early':'#5470C6','ds':'#91CC75','mtlopt':'#EE6666','pad':'#7232A8'}
macros={}

def put(key,val): macros[key]=str(val)
def f(x,n=3): return f'{float(x):.{n}f}'
def ms(x,n=3): return f'{f(x,n)}\\,$\\pm$\\,{f(x,n)}'
def ci_mean(x):
    x=np.asarray(x,float); m=x.mean(); sd=x.std(ddof=1); se=sd/np.sqrt(len(x)); q=tdist.ppf(.975,len(x)-1)
    return m,sd,m-q*se,m+q*se
def temp_scale(p,T):
    z=np.log(np.clip(p,1e-8,1))/T;z-=z.max(1,keepdims=True);z=np.exp(z);return z/z.sum(1,keepdims=True)
def metric(y,p):
    return {'macro_f1':f1_score(y,p.argmax(1),average='macro'),'accuracy':accuracy_score(y,p.argmax(1)),
            'nll':log_loss(y,p,labels=[0,1,2])}
def holm(pvals):
    p=np.asarray(pvals,float);n=len(p);order=np.argsort(p);adj=np.empty(n);running=0
    for rank,idx in enumerate(order):
        running=max(running,(n-rank)*p[idx]);adj[idx]=min(1,running)
    return adj
def tex_table(path,caption,label,headers,rows,wide=True,notes=None):
    env='table*' if wide else 'table';star='*' if wide else ''
    align='l'+''.join(['c']*(len(headers)-1))
    s=[f'\\begin{{{env}}}[t]','\\centering','\\scriptsize',f'\\caption{{{caption}}}',f'\\label{{{label}}}',
       f'\\begin{{tabular}}{{@{{}}{align}@{{}}}}','\\toprule',' & '.join(headers)+' \\\\','\\midrule']
    s += [' & '.join(map(str,r))+' \\\\' for r in rows]
    s += ['\\bottomrule',f'\\end{{tabular}}']
    if notes:s += ['\\\\[2pt]',f'\\begin{{minipage}}{{\\{ "textwidth" if wide else "columnwidth" }}}\\scriptsize {notes}\\end{{minipage}}']
    s += [f'\\end{{{env}}}']
    path.write_text('\n'.join(s)+'\n')

all_metrics={};all_preds={};pairwise=[];main_rows=[];cal_rows=[]
for ds,tag in DATASETS.items():
    m=pd.read_csv(RES/f'{tag}_metrics.csv');all_metrics[ds]=m
    ts=m[m.calibration=='ts'];raw=m[m.calibration=='raw']
    piv=ts.pivot(index='fold',columns='model',values='macro_f1')
    pad=piv['pad'];mtl=piv['mtlopt'];delta=pad-mtl
    dm,dsd,dlo,dhi=ci_mean(delta)
    put(ds+'PadF',f(pad.mean()));put(ds+'MTLF',f(mtl.mean()));put(ds+'PadAcc',f(ts[ts.model=='pad'].accuracy.mean()));put(ds+'MTLAcc',f(ts[ts.model=='mtlopt'].accuracy.mean()))
    put(ds+'DeltaMTL',f'{dm:+.3f}');put(ds+'DeltaCI',f'[{dlo:+.3f}, {dhi:+.3f}]')
    comps=[]
    for model in ORDER:
        if model=='pad' or model not in piv:continue
        d=pad-piv[model];stat=ttest_rel(pad,piv[model]);w=wilcoxon(pad,piv[model]).pvalue if np.any(np.abs(d)>1e-12) else 1.
        dm,sd,lo,hi=ci_mean(d)
        comps.append({'dataset':ds,'baseline':model,'baseline_label':LABELS[model],'pad_mean':pad.mean(),'baseline_mean':piv[model].mean(),'delta':dm,'delta_sd':sd,'ci_low':lo,'ci_high':hi,'p_t':stat.pvalue,'p_wilcoxon':w,'pad_wins':int((d>0).sum()),'folds':len(d)})
    adj=holm([x['p_t'] for x in comps])
    for x,a in zip(comps,adj):x['p_holm']=a
    pairwise.extend(comps)
    pm=next(x for x in comps if x['baseline']=='mtlopt')
    put(ds+'PadVsMTLPHolm',f(pm['p_holm'],3));put(ds+'PairedStatement',f'Holm-adjusted paired $p={pm["p_holm"]:.3f}$')
    if ds=='Multiple':
        if pm['p_holm']<.05 and dm>0:interp='The locked comparison supports a macro-F1 advantage for soft distillation under this protocol.'
        elif pm['p_holm']<.05 and dm<0:interp='The locked comparison favors the simpler single-stage objective under this protocol.'
        else:interp='The interval includes zero, so the locked results do not establish a macro-F1 difference between the two objectives.'
        put('MultiplePrimaryInterpretation',interp)
    for model in ['pad','mtlopt']:
        rr=raw[raw.model==model];tt=ts[ts.model==model]
        if model=='pad':
            put(ds+'PADRawECE',f(rr.ece.mean()));put(ds+'PADTSECE',f(tt.ece.mean()));put(ds+'PADRawNLL',f(rr.nll.mean()));put(ds+'PADTSNLL',f(tt.nll.mean()))
    # Main comparison table rows are completed after both datasets are loaded.
    pred=pd.read_csv(RES/f'{tag}_predictions.csv')
    pred=pred[pred.model.isin(['early','ds','mtlopt','pad'])].copy()
    pieces=[]
    for (fold,model),g in pred.groupby(['fold','model'],sort=False):
        p=temp_scale(g[['p0','p1','p2']].values,float(g.temperature.iloc[0]));h=g.copy();h[['p0','p1','p2']]=p;pieces.append(h)
    all_preds[ds]=pd.concat(pieces,ignore_index=True)

pd.DataFrame(pairwise).to_csv(ANALYSIS/'pairwise.csv',index=False)
for i,model in enumerate(ORDER):
    row=[LABELS[model]]
    for ds in DATASETS:
        ts=all_metrics[ds];ts=ts[(ts.calibration=='ts')&(ts.model==model)]
        row += [ms(ts.macro_f1.mean())+' '+f'({ts.macro_f1.std(ddof=1):.3f})' if False else f'{ts.macro_f1.mean():.3f} $\\pm$ {ts.macro_f1.std(ddof=1):.3f}',f(ts.accuracy.mean()),f(ts.nll.mean()),f(ts.ece.mean())]
    main_rows.append(row)
tex_table(PAPER/'tables/main_results.tex','Clean-input performance after validation-only temperature scaling. Macro-F1 is mean $\\pm$ sample standard deviation over ten folds; other entries are fold means.','tab:main-results',['Model']+sum([[f'{ds} F1',f'{ds} Acc.',f'{ds} NLL',f'{ds} ECE'] for ds in DATASETS],[]),main_rows,True,'D--S denotes Dempster--Shafer fusion; MTLopt is the hard-annotation-only counterpart of PAD. Single is exploratory; Multiple was evaluated after protocol freezing.')

# Dataset audit table.
data_rows=[]
for ds,slug in [('Single','mvsa_single'),('Multiple','mvsa_multiple')]:
    proto=ROOT/f'fair_repo/fair_multimodal_sentiment-main/data/{slug}'
    p=pd.read_csv(proto/'valid_pairlist.txt',header=None,names=['id','y','yt','yi'])
    counts=p.y.value_counts().sort_index();agree=(p.yt==p.yi).mean();put(ds+'Agreement',f'{100*agree:.2f}\\%')
    raw_n=4869 if ds=='Single' else 19600
    data_rows.append([ds,f'{raw_n:,}',f'{len(p):,}',f'{counts[0]:,} / {counts[1]:,} / {counts[2]:,}',f'{100*agree:.2f}\\%','10'])
tex_table(PAPER/'tables/data_table.tex','Dataset and annotation audit. Class counts follow neutral/positive/negative order.','tab:data',['Dataset','Raw records','Valid pairs','Neutral / positive / negative','View agreement','Fixed folds'],data_rows,True,'Valid pairs and all fold indices are exactly those in the public fair-comparison protocol. Raw Multiple records refer to the 19,600 archive image--text pairs.')

# Pooled predictions: subgroup, class, reliability, and risk analyses.
subgroup_rows=[];class_rows=[];fold_subgroups=[];reliability=[];risks=[];risk_curves=[]
for ds,pred in all_preds.items():
    for model in ['early','ds','mtlopt','pad']:
        g=pred[pred.model==model].copy();y=g.y.values;p=g[['p0','p1','p2']].values;pred_y=p.argmax(1);conf=p.max(1)
        order=np.argsort(-conf);sy=y[order];sp=pred_y[order]
        for cov in np.linspace(.1,1,91):
            n=max(1,int(math.ceil(cov*len(y))));risk=float((sy[:n]!=sp[:n]).mean())
            risk_curves.append({'dataset':ds,'model':model,'coverage':cov,'risk':risk})
        n80=int(math.ceil(.8*len(y)));r80=float((sy[:n80]!=sp[:n80]).mean())
        risks.append({'dataset':ds,'model':model,'risk80':r80})
        if model in ['pad','mtlopt']:
            put(ds+('PAD' if model=='pad' else 'MTL')+'RiskEighty',f(r80))
        bins=np.minimum((conf*10).astype(int),9)
        for b in range(10):
            mask=bins==b
            if mask.any():reliability.append({'dataset':ds,'model':model,'bin':b,'confidence':conf[mask].mean(),'accuracy':(pred_y[mask]==y[mask]).mean(),'count':int(mask.sum())})
        if model not in ['pad','mtlopt']:continue
        agree=(g.yt==g.yi).values
        overall=f1_score(y,pred_y,average='macro');af=f1_score(y[agree],pred_y[agree],average='macro');cf=f1_score(y[~agree],pred_y[~agree],average='macro')
        rec=recall_score(y,pred_y,labels=[0,1,2],average=None)
        subgroup_rows.append([ds,LABELS[model],f(overall),f(af),f(cf),f(rec[0]),f(rec[1]),f(rec[2])])
        if model=='pad':put(ds+'PADAgreeF',f(af));put(ds+'PADConflictF',f(cf))
        for c,name in enumerate(['Neutral','Positive','Negative']):class_rows.append({'dataset':ds,'model':model,'class':name,'recall':rec[c]})
        for fold,h in g.groupby('fold'):
            for stratum,mask in [('agree',(h.yt==h.yi).values),('conflict',(h.yt!=h.yi).values)]:
                yy=h.y.values[mask];pp=h[['p0','p1','p2']].values[mask]
                fold_subgroups.append({'dataset':ds,'model':model,'fold':fold,'stratum':stratum,'macro_f1':f1_score(yy,pp.argmax(1),average='macro')})
pd.DataFrame(class_rows).to_csv(ANALYSIS/'class_recall.csv',index=False)
pd.DataFrame(fold_subgroups).to_csv(ANALYSIS/'fold_subgroups.csv',index=False)
pd.DataFrame(reliability).to_csv(ANALYSIS/'reliability.csv',index=False)
pd.DataFrame(risks).to_csv(ANALYSIS/'risk_summary.csv',index=False)
pd.DataFrame(risk_curves).to_csv(ANALYSIS/'risk_curves.csv',index=False)
tex_table(PAPER/'tables/subgroup_table.tex','Pooled out-of-fold subgroup macro-F1 and class recall. Agreement is a post hoc stratum, not an inference input.','tab:subgroups',['Dataset','Model','Overall','Agreement','Conflict','Neutral R','Positive R','Negative R'],subgroup_rows,True)

# Robustness, ablation, timing, and simplex summaries.
robust_rows=[];ablation_rows=[];robust_export=[];simplex=[];robust_stats=[];ablation_stats=[]
for ds,prefix in [('Single','single_robust'),('Multiple','multiple_robust')]:
    r=pd.read_csv(RES/f'{prefix}_metrics.csv')
    r['dataset']=ds
    robust_export.append(r)
    for model in ['early','ds','mtlopt','pad']:
        row=[ds,LABELS[model]]
        for condition in ['clean','missing_text_100','missing_image_100','noise_100']:
            val=r[(r.model==model)&(r.condition==condition)].macro_f1.mean();row.append(f(val))
            short='PAD' if model=='pad' else ('MTL' if model=='mtlopt' else None)
            if short:
                condname={'clean':'CleanF','missing_text_100':'MissingTextF','missing_image_100':'MissingImageF','noise_100':'NoiseF'}[condition]
                put(ds+short+condname,f(val))
        robust_rows.append(row)
    condition_stats=[]
    for condition in r.condition.unique():
        q=r[r.condition==condition].pivot(index='fold',columns='model',values='macro_f1')
        delta=q['pad']-q['mtlopt'];mean,sd,lo,hi=ci_mean(delta)
        condition_stats.append({'dataset':ds,'condition':condition,'delta':mean,'ci_low':lo,'ci_high':hi,
            'p_t':ttest_rel(q['pad'],q['mtlopt']).pvalue,'pad_wins':int((delta>0).sum())})
    adj=holm([z['p_t'] for z in condition_stats])
    for z,a_p in zip(condition_stats,adj):z['p_holm']=a_p
    robust_stats.extend(condition_stats)
    put(ds+'RobustSignificantCount',str(sum(z['p_holm']<.05 for z in condition_stats)))
    a=pd.read_csv(RES/f'{prefix}_ablations.csv')
    clean=r[r.condition=='clean']
    ab=pd.concat([clean[clean.model.isin(['mtlopt','pad'])],a],ignore_index=True)
    names=[('mtlopt','MTLopt (no soft targets)'),('pad_noaux','PAD-noAux'),('pad_nodrop','PAD-noDrop'),('pad','PAD (full)')]
    for model,label in names:
        g=ab[ab.model==model]
        ablation_rows.append([ds,label,f(g.macro_f1.mean()),f(g.accuracy.mean()),f(g.nll.mean()),f(g.ece.mean())])
        if model=='pad_noaux':put(ds+'NoAuxF',f(g.macro_f1.mean()))
        if model=='pad_nodrop':put(ds+'NoDropF',f(g.macro_f1.mean()))
    local_ab=[]
    full=ab[ab.model=='pad'].set_index('fold')
    for model in ['mtlopt','pad_noaux','pad_nodrop']:
        other=ab[ab.model==model].set_index('fold')
        delta=full.macro_f1-other.macro_f1;mean,sd,lo,hi=ci_mean(delta)
        local_ab.append({'dataset':ds,'variant':model,'delta':mean,'ci_low':lo,'ci_high':hi,
            'p_t':ttest_rel(full.macro_f1,other.macro_f1).pvalue,'pad_wins':int((delta>0).sum())})
    adj=holm([z['p_t'] for z in local_ab])
    for z,a_p in zip(local_ab,adj):z['p_holm']=a_p
    ablation_stats.extend(local_ab)
    timing=pd.read_csv(RES/f'{prefix}_timings.csv')
    for model,short in [('pad','PAD'),('mtlopt','MTL')]:
        g=timing[timing.model==model]
        put(ds+short+'TrainSec',f'{g.train_seconds.mean():.1f}~s')
        put(ds+short+'InferenceMs',f'{g.inference_ms_per_sample.mean():.3f}~ms')
    timing.to_csv(ANALYSIS/f'{ds.lower()}_timings.csv',index=False)
    # Read only PAD rows needed for simplex migration.
    selected=[]
    path=RES/f'{prefix}_predictions.csv.gz'
    for chunk in pd.read_csv(path,chunksize=100000):
        h=chunk[(chunk.model=='pad')&chunk.condition.isin(['clean','missing_text_100','missing_image_100'])]
        if len(h):selected.append(h)
    sp=pd.concat(selected,ignore_index=True)
    for (condition,stratum),g in sp.groupby(['condition',sp.yt.eq(sp.yi).map({True:'agree',False:'conflict'})]):
        simplex.append({'dataset':ds,'condition':condition,'stratum':stratum,'p0':g.p0.mean(),'p1':g.p1.mean(),'p2':g.p2.mean(),'n':len(g)})
for ds in DATASETS:
    q=[z for z in ablation_stats if z['dataset']==ds]
    significant=[z for z in q if z['p_holm']<.05]
    if not significant:
        text='no full-versus-ablated macro-F1 contrast is significant after Holm correction, so the component results remain descriptive rather than isolating a necessary term.'
    else:
        parts=[('soft-target removal' if z['variant']=='mtlopt' else 'hard-annotation removal' if z['variant']=='pad_noaux' else 'dropout removal')+(' favors PAD' if z['delta']>0 else ' favors the ablation') for z in significant]
        text='after Holm correction, the significant component contrasts are '+', '.join(parts)+'; the remaining component intervals include zero.'
    put(ds+'AblationInterpretation',text)
pd.concat(robust_export,ignore_index=True).to_csv(ANALYSIS/'robustness_metrics.csv',index=False)
pd.DataFrame(robust_stats).to_csv(ANALYSIS/'robust_pairwise.csv',index=False)
pd.DataFrame(ablation_stats).to_csv(ANALYSIS/'ablation_pairwise.csv',index=False)
pd.DataFrame(simplex).to_csv(ANALYSIS/'simplex.csv',index=False)
tex_table(PAPER/'tables/robustness_table.tex','Selected degradation results after clean-validation temperature scaling. Entries are mean macro-F1 over ten paired folds.','tab:robustness',['Dataset','Model','Clean','No text','No image','Noise $\\sigma=1$'],robust_rows,True,'Complete frontiers, including intermediate missingness and noise levels, appear in Fig.~\\ref{fig:robustness}.')
tex_table(PAPER/'tables/ablation_table.tex','Controlled PAD ablations. All rows use the same projected features, folds, and calibration rule.','tab:ablation',['Dataset','Objective','Macro-F1','Accuracy','NLL','ECE'],ablation_rows,True,'MTLopt is exactly PAD without teacher soft targets; PAD-noAux removes hard unimodal losses; PAD-noDrop removes modality dropout.')

# Calibration table from the main (identical clean-protocol) runs.
calibration_rows=[]
for ds,m in all_metrics.items():
    for model in ['early','ds','mtlopt','pad']:
        raw=m[(m.model==model)&(m.calibration=='raw')];ts=m[(m.model==model)&(m.calibration=='ts')]
        calibration_rows.append([ds,LABELS[model],f(raw.nll.mean()),f(ts.nll.mean()),f(raw.ece.mean()),f(ts.ece.mean())])
tex_table(PAPER/'tables/calibration_table.tex','Negative log-likelihood and 15-bin expected calibration error before and after one validation-fitted temperature.','tab:calibration',['Dataset','Model','Raw NLL','Scaled NLL','Raw ECE','Scaled ECE'],calibration_rows,True)

# Fold-level files used directly by vector figures.
fold_frames=[]
for ds,m in all_metrics.items():
    h=m[(m.calibration=='ts')&m.model.isin(['early','ds','mtlopt','pad'])].copy();h['dataset']=ds;fold_frames.append(h)
pd.concat(fold_frames,ignore_index=True).to_csv(ANALYSIS/'main_fold_metrics.csv',index=False)

# Write macros only after every required result has been found.
required=['SinglePadF','MultiplePadF','SingleDeltaMTL','MultipleDeltaMTL','SinglePADMissingTextF','MultiplePADNoiseF','SingleNoAuxF','MultipleNoDropF','SinglePADRiskEighty','MultipleMTLRiskEighty']
assert all(k in macros for k in required),[k for k in required if k not in macros]
(PAPER/'generated_macros.tex').write_text('% Auto-generated from saved experiment outputs.\n'+'\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k,v in macros.items())+'\n')
(ANALYSIS/'macros.json').write_text(json.dumps(macros,indent=2))
(ANALYSIS/'analysis_manifest.json').write_text(json.dumps({'datasets':DATASETS,'n_pairwise':len(pairwise),'n_subgroup_rows':len(subgroup_rows),'n_risk_points':len(risk_curves),'n_simplex_points':len(simplex),'macro_count':len(macros)},indent=2))
print('Generated',len(macros),'macros,',len(pairwise),'paired comparisons, and all LaTeX tables.')

# Supplementary audit tables (never use the stored test columns for hyperparameter selection).
h=json.loads((RES/'hparam_folds23.json').read_text())
h=pd.DataFrame([{'kind':z['kind'],'aux':z['aw'],'distill':z['dw'],'fold':z['fold'],'val_f1':z['val']['macro_f1']} for z in h])
hs=h.groupby(['kind','aux','distill']).val_f1.agg(['mean','std']).reset_index().sort_values(['kind','distill','aux'])
hrows=[]
for _,z in hs.iterrows():
    label='MTL' if z.kind=='mtl' else 'PAD'
    hrows.append([label,f(z.aux,2),f(z.distill,2),f(z['mean'],4),f(z['std'],4)])
tex_table(PAPER/'tables/hparam_supp.tex','Development hyperparameter audit using validation macro-F1 only (Single folds 2 and 3). The selected configuration was subsequently frozen before confirmation.','tab:hparam-supp',['Model','$\\lambda$','$\\gamma$','Mean validation F1','SD'],hrows,False,'Test columns present in the raw development log are intentionally excluded from this selection table. MTL has $\\gamma=0$; PAD rows vary both auxiliary and distillation weights.')

fold_rows=[]
for ds,m in all_metrics.items():
    p=m[(m.calibration=='ts')&m.model.isin(['pad','mtlopt'])].pivot(index='fold',columns='model',values='macro_f1')
    for fold,z in p.iterrows():fold_rows.append([ds,str(fold),f(z.mtlopt,4),f(z['pad'],4),f'{z["pad"]-z.mtlopt:+.4f}'])
tex_table(PAPER/'tables/per_fold_supp.tex','Complete per-fold macro-F1 values for the decisive PAD versus MTLopt comparison.','tab:per-fold-supp',['Dataset','Fold','MTLopt','PAD','Difference'],fold_rows,False)

pair_rows=[]
for z in pairwise:
    pair_rows.append([z['dataset'],z['baseline_label'],f'{z["delta"]:+.4f}',f'[{z["ci_low"]:+.4f}, {z["ci_high"]:+.4f}]',f(z['p_t'],4),f(z['p_holm'],4),f(z['p_wilcoxon'],4),f'{z["pad_wins"]}/10'])
tex_table(PAPER/'tables/pairwise_supp.tex','Full paired PAD comparisons: mean fold difference, t interval, unadjusted and Holm-adjusted paired t p-values, Wilcoxon diagnostic, and number of favorable folds.','tab:pairwise-supp',['Dataset','Baseline','Difference','95\\% interval','$p_t$','$p_{\\mathrm{Holm}}$','$p_W$','Wins'],pair_rows,True,'Single comparisons are exploratory. The Wilcoxon statistic has very limited resolution with ten paired folds and is reported as a diagnostic, not a replacement for effect sizes.')

teacher_rows=[]
for ds,tag in DATASETS.items():
    for fold in range(1,11):
        z=json.loads((RES/f'{tag}_history_pad_fold{fold}.json').read_text())
        teacher_rows.append([ds,str(fold),str(z['best_epoch']),f(z['best_val_macro_f1'],4),f(z['teacher_text']['best_val_macro_f1'],4),f(z['teacher_image']['best_val_macro_f1'],4)])
tex_table(PAPER/'tables/teacher_supp.tex','Student checkpoint and unimodal-teacher validation macro-F1 by fold. Teacher targets are the corresponding text and image annotations, not the multimodal target.','tab:teacher-supp',['Data','Fold','Student ep.','Student F1','Text F1','Image F1'],teacher_rows,False)

robust_pair_rows=[]
for z in robust_stats:
    robust_pair_rows.append([z['dataset'],z['condition'].replace('_',' '),f'{z["delta"]:+.4f}',f'[{z["ci_low"]:+.4f}, {z["ci_high"]:+.4f}]',f(z['p_t'],4),f(z['p_holm'],4),f'{z["pad_wins"]}/10'])
tex_table(PAPER/'tables/robust_pairwise_supp.tex','Condition-wise PAD minus MTLopt macro-F1 with paired t intervals and Holm correction across the 12 corruption conditions within each dataset.','tab:robust-pairwise-supp',['Dataset','Condition','Difference','95\\% interval','$p_t$','$p_{\\mathrm{Holm}}$','Wins'],robust_pair_rows,True,'Every condition uses identical test masks or noise realizations across models. The clean condition repeats the main paired comparison.')
ab_pair_rows=[]
for z in ablation_stats:
    ab_pair_rows.append([z['dataset'],z['variant'].replace('_',' '),f'{z["delta"]:+.4f}',f'[{z["ci_low"]:+.4f}, {z["ci_high"]:+.4f}]',f(z['p_t'],4),f(z['p_holm'],4),f'{z["pad_wins"]}/10'])
tex_table(PAPER/'tables/ablation_pairwise_supp.tex','Paired clean-input comparisons of full PAD against each controlled ablation, with Holm correction within dataset.','tab:ablation-pairwise-supp',['Dataset','Ablated variant','Difference','95\\% interval','$p_t$','$p_{\\mathrm{Holm}}$','Wins'],ab_pair_rows,True)
