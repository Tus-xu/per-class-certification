"""Descriptive summaries with equal panel weight. No significance test over redraws."""
from common import *
from statistics import mean
rows=[];panels=[]
def avg(D,field):
    ok=[float(x[field]) for x in D if x[field]!='']
    return mean(ok) if ok else None
for tag in ('main','tau30'):
    ef=[x for x in table(OUT/(tag+'_E01.csv')) if x['design']=='primary12' and x['metric']=='increment']
    df=table(OUT/(tag+'_D01.csv'))
    for d,m in itertools.product(ds,models):
        ee={x['estimator']:x for x in ef if x['dataset']==d and x['model']==m}
        dd={x['strategy']:x for x in df if x['dataset']==d and x['model']==m}
        p=dd['continuous_dp']
        panels.append(dict(reference=tag,dataset=d,model=m,K=p['K'],Ke=p['Ke'],target_expected_gain=ee['tier3']['conditional_reference_count'],target_single_gain=ee['tier3']['target_primary_count'],**{k+'_abs_pp':r['abs_mae_pp'] for k,r in ee.items()},**{k+'_vs_uniform':r['paired_vs_uniform_finite'] for k,r in dd.items() if k!='uniform'},draw=p['paired_vs_uniform_fixed'],replan=p['replan_replay_mean'],replay_low=p['paired_vs_uniform_replay_q025'],replay_high=p['paired_vs_uniform_replay_q975']))
    valid={(x['dataset'],x['model']) for x in ef if x['estimator']=='tier2' and x['abs_mae_pp']!=''}
    subsets={'all':lambda x:True,'without_Granite':lambda x:x['model']!='Model02','fixed_beta_common':lambda x:(x['dataset'],x['model']) in valid}
    for d in ds:
        subsets[d]=lambda x,d=d:x['dataset']==d
        subsets['without_'+d]=lambda x,d=d:x['dataset']!=d
    for m in models:subsets[m]=lambda x,m=m:x['model']==m
    for sub,include in subsets.items():
        for k in ['tier1','tier2','tier3','jeffreys','no_change']:
            g=[x for x in ef if include(x) and x['estimator']==k]
            rows.append(dict(reference=tag,scope=sub,outcome='E01 gain MAE pp',method=k,n_fixed=sum(x['abs_mae_pp']!='' for x in g),n_redraw=sum(x['repeated_mae_pp']!='' for x in g),pool=avg(g,'abs_mae_pp'),draw=avg(g,'single_mae_pp'),redraw=avg(g,'repeated_mae_pp')))
        if sub=='fixed_beta_common':continue
        for k in ['uniform','random','near_line','low_recall','continuous_dp','continuous_jeffreys']:
            g=[x for x in df if include(x) and x['strategy']==k]
            rows.append(dict(reference=tag,scope=sub,outcome='D01 vs uniform classes',method=k,n_fixed=len(g),n_redraw=len(g),pool=avg(g,'paired_vs_uniform_finite'),draw=avg(g,'paired_vs_uniform_fixed'),redraw=avg(g,'replan_replay_mean')))
save('summary.csv',rows);save('paired_panels.csv',panels)
print('Panel comparisons:',len(panels),'aggregates:',len(rows))

