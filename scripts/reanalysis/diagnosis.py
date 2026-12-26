"""Post-hoc checks of the original validation panels only. No threshold selection."""
from common import *
from per_class_cert.eval import triage as tr
tri=read(E/'release/triage.json')
classes={(r['dataset'],r['model'],r['label']):r for r in table(OUT/'main_classes.csv')}
val=list(tr.VALIDATION_FAMILIES)
eta=tri['eta_threshold'];assert eta==.005
records=[];exact=[];assignment=collections.Counter()
for d in ds:
    L=lock(d);meta=info(L)
    labels,mask,names,inv=meta
    def panel(role):
        inv1=inv if role=='pilot' else an._hidden_inventory(L,list(inv),role)
        items=an._primary_role_items(d,inv1,20261210,role)
        gold={iid:l for l,g in items.items() for iid in g}
        preds={}
        for m in models:
            sc=scores(m,d,role)
            preds[m]={iid:names.get(sc[iid].parsed_label) for iid in gold}
        return gold,preds
    gold,preds=panel('pilot')
    feats=tr.build_pilot_features(d,labels,gold,preds,required_models=models)
    # Assign the candidate codes before computing target outcomes
    typed=[(u,tr.classify_word(u),tr.classify_eta(u,eta)) for u in feats if u.fit_ready]
    if d in val:
        tg,tp=panel('target')
        out={m:tr._count_panel(tg,tp[m],set(labels)) for m in models}
        for m in models:
            ref=next(y for y in tri['error_investigation']['panels'] if y['model_id']==m and y['dataset_id']==d)
            assert sum(out[m].inbound.values())==ref['target_legal_errors'] and sum(out[m].invalid.values())==ref['target_invalid_count']
    for u,word,e in typed:
        m,l=u.model_id,u.label_id
        if word.startswith('2'):
            count2=('2a' if u.c>=(3 if d in ('MASSIVE_enUS','BANKING77') else 4) else '2b')
            assert e==count2
            assignment['all']+=1;assignment['validation' if d in val else 'development']+=1
        if d not in val:continue
        n=sum(out[m].outbound.get(l,{}).get(dest,0)>0 for dest in u.top3)
        c=classes[u.key]
        assert u.c==int(c['c12'])
        records.append(dict(dataset=d,model=m,label=l,source=tr.VALIDATION_FAMILIES[d],code_k=word,code_e=e,
            c=u.c,certified=u.certified,invalid=u.invalid_count,pilot_preds=u.n_predicted,pi=u.pi,eta=u.eta,kappa=u.kappa,legal_errors=u.outbound_errors,
            targets_top3=len(u.top3),recur=n,recurrence=n/len(u.top3) if u.top3 else None,
            target_preds=out[m].predicted[l],target_pi=out[m].predicted[l]/12,target_legal_wrong=sum(out[m].outbound.get(l,{}).values()),target_hits=out[m].hits[l],delta6=float(c['reserve_P18'])-float(c['reserve_P12'])))
assert len(records)==888 and assignment['validation']==309
save('diagnostic_records.csv',records)
def mean(u):return float(np.mean(u)) if u else None
def report(sub):
    q=[x for x in sub if x['targets_top3']]
    return dict(n=len(sub),records_with_edges=len(q),edges=sum(x['targets_top3'] for x in q),recur=sum(x['recur'] for x in q),record_mean=mean([x['recurrence'] for x in q]),sources=list(sorted(set(x['source'] for x in q))))
resp={}
for split,meth in [('code_k','word_kappa'),('code_e','eta_sensitivity')]:
    resp[split]={}
    for row in tri['strategies'][meth]['types']:
        typ=row['type_id']
        if typ=='no_support':continue
        sub=[x for x in records if x[split]==typ]
        wt=tr._weights([(x['dataset'],x['model'],x['label']) for x in sub])
        delta=float(np.average([x['delta6'] for x in sub],weights=wt))
        assert abs(delta-row['observed_delta'][5])<1e-9 and len(sub)==row['n_rows']
        resp[split][typ]=dict(n=len(sub),delta6=delta)
group2=[r for r in records if r['code_k'].startswith('2')]
def summaries(group2):
    return {code:report([x for x in group2 if x['code_k']==code]) for code in ('2a','2b')}
strata=[];by_p=collections.defaultdict(list)
for d,m,j in itertools.product(val,models,range(1,12)):
    sub=[r for r in group2 if r['dataset']==d and r['model']==m and r['legal_errors']==j]
    if not sub:continue
    a,b=summaries(sub).values()
    value=a['record_mean']-b['record_mean'] if a['n']*b['n']>0 else None
    if value is not None:by_p[d,m].append(value)
    strata.append(dict(dataset=d,model=m,legal_errors=j,n_high=a['n'],n_low=b['n'],rate_high=a['record_mean'],rate_low=b['record_mean'],delta=value))
save('matched_strata.csv',strata)
overlap=[x for x in strata if x['delta']!=None]
paired=dict(strata=len(overlap),panels=len(by_p),n=sum(x['n_high']+x['n_low'] for x in overlap),high=mean([x['rate_high'] for x in overlap]),low=mean([x['rate_low'] for x in overlap]),difference=mean([x['delta'] for x in overlap]),panel_difference=mean([mean(p) for p in by_p.values()]),by_panel={d+'/'+m:mean(p) for (d,m),p in by_p.items()})
pi={}
for h in (1.5,2):
    for high in (True,False):
        sub=[r for r in records if r['certified'] and (r['pi']>h)==high]
        pi[str(h)+'_'+str(high)]=dict(n=len(sub),above_again=sum(x['target_pi']>h for x in sub),sources=sorted(set(x['source'] for x in sub)),by_source={s:[sum(x['target_pi']>h for x in sub if x['source']==s),sum(x['source']==s for x in sub)] for s in ['Wikipedia','MASSIVE']})
subpol={k:{(r['dataset_id'],r['model_id']):r['net_expected'] for r in s['panels']} for k,s in tri['strategies'].items()}
panel=[]
for d,m in itertools.product(val,models):
    de=subpol['eta_sensitivity'][d,m]-subpol['word_kappa'][d,m]
    panel.append(dict(dataset=d,model=m,**{k:v[d,m] for k,v in subpol.items()},delta=de))
save('diagnostic_panels.csv',panel)
out=dict(records=len(records),assignment=assignment,disagreements_with_count=0,types=resp,edge_recurrence=summaries(group2),overlap=paired,pi=pi,overall=mean([r['delta'] for r in panel]),by_dataset={d:mean([r['delta'] for r in panel if r['dataset']==d]) for d in val},without_maven=mean([r['delta'] for r in panel if r['dataset']!='maven']))
js('diagnostics.json',out);print(json.dumps(out,indent=1))

