"""Calculate the forecasts and allocations from pilot files only."""
from common import *
from scipy.stats import binom,betabinom
from functools import lru_cache
def keys(K,t):
    k=np.asarray([k_star(n,t,.025/K) for n in range(25)],dtype=int)
    # independent direct check
    for n in range(1,25):
        k2=next((b for b in range(1,n+1) if sum(math.comb(n,j)*t**j*(1-t)**(n-j) for j in range(b,n+1))<=.025/K),n+1)
        assert k[n]==k2
    return k
def util(n,k,m,kind):
    return np.array([de._utility_probability(n,int(k),c,m,kind) for c in range(m+1)])
def predict(C,m,k,mask,main):
    E=C.shape[1]
    # one fit per row, irrespective of the evaluation criterion
    fit=[an.tier2(an._pilot_summary(c,m,mask),0)[1] for c in C]
    valid=np.array([s.defined for s in fit])
    a,b=np.array([[s.a,s.b] for s in fit if s.defined]).reshape(-1,2).T
    pr=[]
    for n in [m,2*m]:
        line=int(k[n])
        p2=np.full(len(C),np.nan)
        if valid.any():
            p2[valid]=np.clip(betabinom.pmf(np.arange(line,n+1)[:,None],n,a,b).sum(axis=0),0,1)*E
        pl=util(n,k[n],m,de.TIER_PLUGIN)[C]
        je=util(n,k[n],m,de.TIER_JEFFREYS)[C]
        pr.append(np.column_stack(((C>=k[m]).sum(1),binom.sf(line-1,n,(C/m).mean(1))*E,p2,pl.sum(1),je.sum(1))))
    return np.stack(pr,-1)
@lru_cache(maxsize=800)
def random_b(d,j,E):
    return de.random_strategy(np.zeros((E,13)),6*E,12,random_seed_for(d,j)).b
def allocate(d,C,k):
    E=C.shape[1];B=6*E;alloc=[];pred=[]
    u,jf=[np.array([util(n,k[n],12,kind) for n in range(12,25)]).T for kind in (de.TIER_PLUGIN,de.TIER_JEFFREYS)]
    for j,c in enumerate(C[:101]):
        P,J=u[c],jf[c]
        def fill(order):
            return de._spend_sequential(P,np.argsort(order,kind='stable'),B,12).b
        b=np.array([[6]*E,random_b(d,j,E),fill(c),fill(abs(c-int(k[12]))),de.dp_solve(P,B,12).b,de.dp_solve(J,B,12).b],dtype=np.int16)
        assert np.all(b.sum(1)==B) and b.min()>=0 and b.max()<=12
        alloc.append(b)
        pred.append([float((x[np.arange(E),bb]-x[:,0]).sum()) for x,bb in zip([P]*5+[J],b)])
    return np.stack(alloc),np.asarray(pred)
epols=['no_change','tier1','tier2','tier3','jeffreys']
pols=['uniform','random','low_recall','near_line','continuous_dp','continuous_jeffreys']
def perms(d,inv,hs,role,phase,n,maxn):
    # the original independent PCG64 stream per class/role/replicate, shared between models
    C=np.zeros((4,n,len(inv),maxn+1),dtype=np.int16)
    for col,label in enumerate(inv):
        H=np.stack([h[col] for h in hs])
        ords=np.stack([an.generator(an.derive_seed_u64(20261210,phase,d,role,label,j)).permutation(H.shape[1])[:maxn] for j in range(1,n+1)])
        np.cumsum(H[:,ords],axis=2,out=C[:,:,col,1:])
    return C
def verify_b(d,m,inv,b):
    plan=read(root(m)/'COMMITTED_PLAN'/(d+'.jsonl'))['D01']['primary12']
    for j,rows in enumerate([plan['plans']]+[r['plans'] for r in plan['replan_rounds']]):
        same=[x for x in rows if x['strategy'] in pols and x['cost_mode']=='exact_cost' and x['actual_extra_cost']==6*len(inv)]
        assert len(same)==6
        for x in same:
            got=b[j,pols.index(x['strategy'])]
            expected=[x['b_by_label'][l] for l in inv]
            assert np.array_equal(got,expected),(m,d,x['strategy'],j)
def plan_all(tag):
    original=tag=='main'
    assert original or (tag=='tau30' and read(OUT/'baseline_checks.json')['all_passed'])
    assert read(OUT/'integrity.json')['disagreements']==0
    t=tau() if original else .30
    store=Path('private_cache');store.mkdir(exist_ok=True)
    summary=[];fixed=[]
    for d in ds:
        L=lock(d);meta=info(L)
        labs,mask,names,inv=meta;K=len(labs);k=keys(K,t)
        phits=[mat(L,d,'pilot',m,meta)[2] for m in models]
        repeat=perms(d,inv,phits,'pilot','pilot_replay',1000,12)
        for ix,m in enumerate(models):
            prim=rng(d,inv,phits[ix],'pilot','primary',0,12)
            C=np.concatenate((prim,repeat[ix]))
            assert np.array_equal(rng(d,inv,phits[ix],'pilot','pilot_replay',3,12),C[1:4])
            pr=predict(C[:,:,12],12,k,mask,original)
            low=predict(C[:1,:,6],6,k,mask,True) if original else np.array([])
            b,pred=allocate(d,C[:,:,12],k)
            if original:verify_b(d,m,inv,b)
            q=store/(tag+'_'+d+'_'+m+'.npz')
            np.savez(q,pr=pr,b=b,pred=pred,low=low,k=k,t=t,c=C[:,:,12])
            signature=hashlib.sha256(b.tobytes()+pr.tobytes()+pred.tobytes()+low.tobytes()+k.tobytes()).hexdigest()
            summary.append(dict(dataset=d,model=m,tau=t,K=K,Ke=len(inv),k6=k[6],k12=k[12],k24=k[24],sha256=signature))
            for jj,l in enumerate(inv):
                fixed.append(dict(dataset=d,model=m,label_id=l,pilot_hits=C[0,jj,12],**dict(zip(pols,b[0,:,jj]))))
        print('planned',tag,d,flush=True)
    save(tag+'_planned.csv',summary);save(tag+'_allocation.csv',fixed)
    js(tag+'_sealed.json',{key:digest(OUT/(tag+'_'+key+'.csv')) for key in ['planned','allocation']})
if __name__=='__main__':plan_all(sys.argv[1])

