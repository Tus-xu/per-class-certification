"""Descriptive D01 decomposition added after seeing the reference comparison.
P = same vector uniformly permuted among evaluable classes (no tuning, all panels).
Use exact permutation expectation via linearity, not a simulated null distribution.
U = uniform value. D - U = (D - P) + (P - U). No new certification list.
"""
from common import *
from functools import lru_cache
from statistics import mean
@lru_cache(None)
def p(N,H,b,K,tag):
    n=12+b
    k=cut(K,tag,n)
    return sum(math.comb(H,x)*math.comb(N-H,n-x) for x in range(k,n+1))/math.comb(N,n)
@lru_cache(None)
def cut(K,tag,n):return k_star(n,tau() if tag=='main' else .30,.025/K)
rows=[]
for tag in ['main','tau30']:
    classes=table(OUT/(tag+'_classes.csv'))
    allocations=table(OUT/(tag+'_allocation.csv'))
    for r in table(OUT/(tag+'_D01.csv')):
        d,m,policy,K=r['dataset'],r['model'],r['strategy'],int(r['K'])
        c=[x for x in classes if x['dataset']==d and x['model']==m]
        a=[x for x in allocations if x['dataset']==d and x['model']==m]
        assert [x['label'] for x in c]==[x['label_id'] for x in a]
        b=np.array([int(u[policy]) for u in a])
        assert b.sum()==6*len(c) and b.max()<=12 and b.min()>=0
        M=np.array([[p(int(x['reserve_N']),int(x['reserve_H']),j,K,tag) for j in range(13)] for x in c])
        real=float(M[range(len(c)),b].sum());uni=float(M[:,6].sum())
        perm=float(M[:,b].sum()/len(c))
        assert abs(real-float(r['finite_S_final']))<1e-9
        assert abs(real-uni-float(r['paired_vs_uniform_finite']))<1e-9
        assert abs(perm-np.dot(M.mean(0),np.bincount(b,minlength=13)))<1e-9
        rows.append(dict(tag=tag,dataset=d,model=m,strategy=policy,uniform=uni,planned=real,permuted_expectation=perm,vs_uniform=real-uni,matching=real-perm,shape=perm-uni))
save('allocation_identity.csv',rows)
for (tag,pol) in itertools.product(['main','tau30'],['continuous_dp','continuous_jeffreys','near_line']):
    sub=[x for x in rows if x['tag']==tag and x['strategy']==pol]
    print(tag,pol,[(k,round(mean(x[k] for x in sub),5)) for k in ('planned','permuted_expectation','uniform','matching','shape','vs_uniform')],sum(x['matching']>1e-10 for x in sub))

