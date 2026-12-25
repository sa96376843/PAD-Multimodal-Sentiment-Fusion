"""Read full protocol labels and all paired PAD folds. No training or imputation."""
import csv, statistics as st, json
from collections import Counter
from pathlib import Path
src=Path(__file__).resolve().parent
root=src.parent if (src.parent/'analysis').exists() else next(src.parent.parent.glob('*LaTeX*/PAD_reproducibility'))
def rows(p):
    with (root/p).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def tex(key,val):
    macros.append(r'\newcommand{\%s}{%s}'%(key,val))
macros=[]
with (root/'fair_repo/fair_multimodal_sentiment-main/data/mvsa_multiple/valid_pairlist.txt').open() as f:
    data=[tuple(map(int,r)) for r in csv.reader(f)]
assert len(set(r[0] for r in data))==len(data)==17025
pairs=Counter((t,i,y) for _,y,t,i in data)
for r in rows('analysis/reviewer/label_conditional_counts.csv'):
    if r['dataset']=='Multiple':
        assert all(int(r[k])==pairs[int(r['text_label']),int(r['image_label']),j] for j,k in enumerate(('neutral','positive','negative')))
assert {k for k in pairs if k[2]==1}=={(0,1,1),(1,0,1),(1,1,1)}
n=sum(t!=i for _,y,t,i in data)
assert pairs.most_common() and max((v,k) for k,v in pairs.items() if k[0]!=k[1])[1]==(0,1,1)
tex('conflicts',f'{n:,}')
tex('totalpairs',f'{len(data):,}')
tex('confpct',f'{100*n/len(data):.1f}'+r'\%')
tex('examplecount',f'{pairs[0,1,1]:,}')
cfg=json.loads((root/'experiment/results/protocol_freeze.json').read_text())
assert cfg['confirmation_test_metrics_viewed']==False and cfg['confirmation_dataset']=='MVSA-Multiple'
folds=rows('experiment/results/multiple_robust_metrics.csv')
for key,cond in [('Clean','clean'),('NoText','missing_text_100'),('NoImage','missing_image_100'),('Noisy','noise_100')]:
    r=[s for s in folds if s['dataset']=='multiple' and s['model']=='pad' and s['condition']==cond]
    assert sorted(int(s['fold']) for s in r)==list(range(1,11))
    v=[float(s['macro_f1']) for s in r]

    tex('score'+key,f'{st.mean(v):.3f}')
    tex('sd'+key,f'{st.stdev(v):.3f}')
groups={'Agree':Counter(),'Conflict':Counter()}
seen=set()
labels={i:(y,t,v) for i,y,t,v in data}
with (root/'experiment/results/multiple_full_predictions.csv').open(encoding='utf-8-sig') as f:
    for s in csv.DictReader(f):
        if s['model']!='pad': continue
        i,y,t,v=[int(s[k]) for k in ['id','y','yt','yi']]
        assert i not in seen and labels[i]==(y,t,v)
        seen.add(i)
        pred=max(range(3),key=lambda k:float(s['p'+str(k)]))
        groups['Agree' if t==v else 'Conflict'][y,pred]+=1
assert seen==set(labels)
for name,g in groups.items():
    def f1(k):
        denom=sum(g[k,j]+g[j,k] for j in range(3))
        return 2*g[k,k]/denom if denom else 0
    tex('pooled'+name,f'{st.mean(f1(k) for k in range(3)):.3f}')
    tex('count'+name,f'{sum(g.values()):,}')
def effect(key,r):
    assert int(r['folds'])==10
    m,l,h=[float(r[x]) for x in ['delta','ci_low','ci_high']]
    assert -.03<l<m<h<.03
    assert abs(m-l-2.26215716*float(r['delta_sd'])/10**.5)<1e-7
    tex(key+'Value',f'{m:+.4f}')
    for suffix,x in zip(['Mean','Low','High'],[m,l,h]):
        tex(key+suffix,f'{x*1000:.6f}')
pair=rows('analysis/pairwise.csv')
for dataset in ['Single','Multiple']:
    r,=[s for s in pair if s['dataset']==dataset and s['baseline']=='mtlopt']
    assert abs(float(r['pad_mean'])-float(r['baseline_mean'])-float(r['delta']))<1e-9
    effect('test'+dataset,r)
controls=[s for s in rows('analysis/reviewer/privileged_control_pairwise.csv') if s['dataset']=='Multiple']
assert len(controls)==6
tex('significant',sum(float(s['p_holm'])<.05 for s in controls))
tex('comparisons',len(controls))
for key,model in [('Hard','mtlopt'),('Shuffle','soft_permuted')]:
    s,=[s for s in controls if s['left']=='pad' and s['right']==model]
    if key=='Hard':assert s['delta']==r['delta']
    effect('ctl'+key,s)
(src/'evidence.tex').write_text('\n'.join(macros)+'\n',encoding='ascii')
print(*macros,sep='\n')
