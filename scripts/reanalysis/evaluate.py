"""Score sealed forecasts and plans. Throws on any discrepancy with r1.2."""
from common import *
from plan import epols,pols,perms,keys
from scipy.stats import hypergeom
import time
def finite(H,k,ns):
    N=np.array([len(r) for r in H]);success=np.array([r.sum() for r in H])
    return np.stack([hypergeom.sf(int(k[n])-1,N,success,n) for n in ns],axis=1)
def nz(x):return float(x) if np.isfinite(x) else None
def diff(f):return np.column_stack([f,f[:,1]-f[:,0]])
def assess(tag):
    base=(tag=='main')
    seal=read(OUT/(tag+'_sealed.json'))
    for key,v in seal.items():assert digest(OUT/(tag+'_'+key+'.csv'))==v
    hashes={(z['dataset'],z['model']):z['sha256'] for z in table(OUT/(tag+'_planned.csv'))}
    assert len(hashes)==24
    E0={(x['dataset_id'],x['model_id'],x['design'],x['estimator'],x['metric'],int(x['target_n'])):x for x in table(E/'paper/table3.csv') if x['metric'] in ['level','increment']}
    D0={(x['dataset_id'],x['model_id'],x['strategy']):x for x in table(E/'paper/table4.csv') if x['design']=='primary12' and x['is_main_budget']=='True' and x['cost_mode']=='exact_cost'}
    erows=[];drows=[];per=[];classrows=[];checks=[]
    def check(r,source,fields):
        for field in fields:
            x,y=r[field],source[field]
            if x is None:assert y=='' or y is None,(field,x,y);continue
            assert abs(float(x)-float(y))<1e-8,(d,m,r.get('estimator',r.get('strategy')),field,x,y)
            checks.append(abs(float(x)-float(y)))
    for d in ds:
        L=lock(d);meta=info(L);labels,mask,names,pilot=meta;K=len(labels);ke=len(pilot);ii=np.arange(ke)
        regs=[mat(L,d,'reserve',m,meta) for m in models]
        inv=regs[0][0];rc=[x[2] for x in regs]
        reps=perms(d,inv,rc,'reserve','reserve_replay',1000,24)
        repl=perms(d,inv,rc,'reserve','reserve_replan',100,24)
        for im,m in enumerate(models):
            item=dict(dataset=d,model=m,K=K,Ke=ke)
            z=np.load(Path('private_cache')/(tag+'_'+d+'_'+m+'.npz'))
            k,b,pr,pred,low,c=[z[key] for key in ['k','b','pr','pred','low','c']]
            assert hashlib.sha256(b.tobytes()+pr.tobytes()+pred.tobytes()+low.tobytes()+k.tobytes()).hexdigest()==hashes[d,m]
            assert np.array_equal(k,keys(K,tau() if base else .3))
            tiv,_,th=mat(L,d,'target',m,meta)
            tc=rng(d,tiv,th,'target','primary',0,24)[0]
            rprim=rng(d,inv,rc[im],'reserve','primary',0,24)[0]
            nlist=[6,12] if base else [12]
            for n in nlist:
                design='primary12' if n==12 else 'low6'
                polled=pr if n==12 else low
                ns=[n,2*n]
                f=finite(th,k,ns);actual=tc[:,ns]>=k[ns]
                F=diff(f.sum(0)[None,:])[0];U=diff(actual.sum(0)[None,:])[0]
                for j,pol in enumerate(epols):
                    forecasts=diff(polled[:,j,:])
                    for it,(metric,size) in enumerate([('level',n),('level',2*n),('increment',2*n)]):
                        ff=forecasts[0,it];res=forecasts[1:,it];res=res[np.isfinite(res)]
                        row=dict(**item,design=design,estimator=pol,metric=metric,target_n=size,conditional_reference_count=F[it],target_primary_count=U[it],
                            fixed_predicted_count=nz(ff),fixed_error_pp=nz((ff-F[it])*100/K),abs_mae_pp=nz(abs(ff-F[it])*100/K),single_mae_pp=nz(abs(ff-U[it])*100/K),
                            repeated_n=len(res) if n==12 else None,repeated_mae_pp=(abs(res-F[it]).mean()*100/K if len(res) else None))
                        if base:
                            ref=E0[d,m,design,pol,metric,size]
                            check(row,ref,['conditional_reference_count','target_primary_count','fixed_predicted_count','fixed_error_pp']+(['repeated_n','repeated_mae_pp'] if n==12 else []))
                        erows.append(row)
            ns=np.arange(12,25)
            fin=finite(rc[im],k,ns)
            passR=rprim[:,12:]>=k[12:];s0=passR[:,0].sum()
            sim=reps[im,:,:,12:]>=k[12:];sim100=repl[im,:,:,12:]>=k[12:]
            for j,l in enumerate(inv):
                assert list(tiv)[j]==l==list(pilot)[j]
                classrows.append(dict(**item,label=l,c12=c[0,j],K12=k[12],K24=k[24],target_N=len(th[j]),target_H=th[j].sum(),target_c12=tc[j,12],target_c24=tc[j,24],reserve_N=len(rc[im][j]),reserve_H=rc[im][j].sum(),target_P12=f[j,0],target_P24=f[j,1],reserve_P12=fin[j,0],reserve_P18=fin[j,6],reserve_P24=fin[j,12],reserve_Pplan=fin[j,b[0,4,j]],plan_b=b[0,4,j]))
            for j,pol in enumerate(pols):
                cost=b[0,j]
                delta=sim[:,ii,cost].sum(1)-sim[:,:,6].sum(1)
                redraw=sim100[np.arange(100)[:,None],ii,b[1:,j,:]].sum(1)-sim100[:,:,6].sum(1)
                final=passR[ii,cost]
                pool=fin[ii,cost].sum()
                row=dict(**item,strategy=pol,actual_extra_cost=cost.sum(),predicted_net=pred[0,j],finite_S_base=fin[:,0].sum(),finite_S_final=pool,finite_net=pool-fin[:,0].sum(),paired_vs_uniform_finite=pool-fin[:,6].sum(),paired_vs_uniform_finite_pp_full=(pool-fin[:,6].sum())*100/K,
                    fixed_S_base=s0,fixed_S_final=final.sum(),fixed_new=(~passR[:,0]&final).sum(),fixed_lost=(passR[:,0]&~final).sum(),paired_vs_uniform_fixed=final.sum()-passR[:,6].sum(),
                    paired_vs_uniform_replay_mean=delta.mean(),paired_vs_uniform_replay_q025=np.quantile(delta,.025),paired_vs_uniform_replay_q975=np.quantile(delta,.975),replan_replay_mean=redraw.mean(),wins=int(sum(redraw>0)),ties=int(sum(redraw==0)),losses=int(sum(redraw<0)),replan_pool_mean=(fin[ii,b[1:,j,:]].sum(1)-fin[:,6].sum()).mean())
                if base:
                    ref=D0[d,m,pol];check(row,ref,list(row)[5:-5])
                    rr=read(E/'release/cells'/m/(d+'.json'))['D01']['primary12']['replan']['strategies'][pol]
                    check(row,dict(replan_replay_mean=rr['paired_vs_uniform']['mean'],wins=round(rr['positive']*100),ties=round(rr['zero']*100),losses=round(rr['negative']*100)),['replan_replay_mean','wins','ties','losses'])
                drows.append(row)
                for t,h in enumerate(redraw):per.append(dict(dataset=d,model=m,strategy=pol,rep=t+1,vs_uniform=int(h)))
        print('scored',tag,d,flush=True)
    assert len(drows)==144 and len(classrows)==2140 and len(erows)==(720 if base else 360)
    save(tag+'_E01.csv',erows);save(tag+'_D01.csv',drows);save(tag+'_replan.csv',per);save(tag+'_classes.csv',classrows)
    if base:js('baseline_checks.json',dict(all_passed=True,panels=24,E_rows=len(erows),D_rows=len(drows),allocation_vectors=24*101*6,numeric_checks=len(checks),max_abs_diff=max(checks),atol=1.e-8))
    for rows,which,key in [(erows,'estimator','abs_mae_pp'),(drows,'strategy','paired_vs_uniform_finite')]:
        for name in sorted(set(x[which] for x in rows)):
            values=[x[key] for x in rows if x[which]==name and x.get('metric','increment')=='increment' and x.get('design','primary12')=='primary12' and x[key]!=None]
            print(name,key,len(values),np.mean(values))
if __name__=='__main__':assess(sys.argv[1])

