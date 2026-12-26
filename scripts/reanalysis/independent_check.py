"""Independent analytic checks of the planning and finite-pool calculations."""
from common import *
from plan import util
from fractions import Fraction
from functools import lru_cache
import warnings
@lru_cache(None)
def je(n,k,c):
    # Beta-binomial with Jeffreys prior via integer rising products (exact rational)
    rise=lambda a,t: math.prod(range(a,a+2*t,2))
    return float(Fraction(sum(math.comb(n,x)*rise(2*c+1,x)*rise(25-2*c,n-x) for x in range(k,n+1)),rise(26,n)))
def hg(N,H,n,k):
    return sum(math.comb(H,x)*math.comb(N-H,n-x) for x in range(k,n+1))/math.comb(N,n)
def bn(n,k,c):
    return sum(math.comb(n,x)*c**x*(12-c)**(n-x) for x in range(k,n+1))/12**n
out={}
for tag in ['main','tau30']:
    vals=[];ix=0;diff=0;primdiff=0;prerr=[];perr=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for d in ds:
            for m in models:
                z=np.load(Path('private_cache')/(tag+'_'+d+'_'+m+'.npz'))
                k,b,pr,c=[z[name] for name in ['k','b','pr','c']]
                jf=np.array([[je(n,int(k[n]),x) for n in range(12,25)] for x in range(13)])
                orig=np.stack([util(n,k[n],12,de.TIER_JEFFREYS) for n in range(12,25)],1)
                vals.append(float(abs(jf-orig).max()))
                pl=np.array([[bn(n,int(k[n]),x) for n in range(12,25)] for x in range(13)])
                for j,U in [(3,pl),(4,jf)]:
                    alt=U[:,[0,12]][c].sum(axis=1)
                    prerr.append(float(np.abs(alt-pr[:,j,:]).max()))
                for j,row in enumerate(c[:101]):
                    proposal=de.dp_solve(jf[row],6*len(row),12)
                    ix+=1
                    if not np.array_equal(proposal.b,b[j,5]):
                        diff+=1;primdiff+=int(j==0)
                # forward DP maxima independent of backward reconstruction, both policies
                for j,U in [(4,pl),(5,jf)]:
                    B=6*len(c[0]);v=np.full(B+1,-np.inf);v[0]=0
                    for u in U[c[0]]:
                        v=np.maximum.reduce([np.concatenate((np.full(bb,-np.inf),v[:B+1-bb]+x)) for bb,x in enumerate(u)])
                    perr.append(abs(float(v[-1]-U[c[0],b[0,j]].sum())))
    ferr=[]
    for r in table(OUT/(tag+'_classes.csv')):
        for role in ['target','reserve']:
            N=int(r[role+'_N']);H=int(r[role+'_H'])
            for n in [12,24]:
                ref=hg(N,H,n,int(r['K'+str(n)]))
                ferr.append(abs(ref-float(r[role+'_P'+str(n)])))
    out[tag]=dict(quad_warnings=len(caught),max_err_jeff_probability=max(vals),max_err_predicted_count=max(prerr),jeff_allocations_checked=ix,fixed_changes=primdiff,all_changes=diff,max_loss_vs_forward_optimum=max(perr),finite_pool_checks=len(ferr),max_err_finite=max(ferr))
    print(tag,out[tag],flush=True)
js('independent_check.json',out)

