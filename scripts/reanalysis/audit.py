from common import *
import sqlite3
arc=E/'full_cloud_archive/full_archive_20261215.tar.gz'
sha=digest(arc)
assert sha=='cd100c5e9fb4b0db5b7bca08f03cc4b2291fbc9242d6b9cacc99e16b2f29e3ec'
manifest=list(lines(R/'manifest.jsonl'))
assert len(manifest)==5325
db=sqlite3.connect((R/'run_state.db').as_uri()+'?mode=ro&immutable=1',uri=True)
assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
db.close()
for x in manifest:
    f=R/x['run_id']/x['stage']/x['shard']
    assert digest(f)==x['committed_hash'],str(f)
print('all committed hashes verified',flush=True)
cc=read(E/'release/release_manifest.json')['cells']
assert len(cc)==24
for c in cc:assert digest(E/'release'/c['path'])==c['sha256']==digest(A/'release'/c['path']) and c['status']=='accepted'
for f,h in read(E/'paper/report_manifest.json')['artifact_sha256'].items():assert digest(E/'paper'/f)==h==digest(A/'paper'/f)
audit=[];counts=[];files=[]
for m in models:
    folder=A/'requests'/m
    man=read(folder/'request_manifest.json')
    for fname,key in [('request_membership','membership'),('content_requests','requests')]:
        assert digest(folder/(fname+'.jsonl'))==man[key+'_sha256']
    members={(x['dataset_id'],x['role'],x['instance_id']):x['content_request_id'] for x in lines(folder/'request_membership.jsonl')}
    requests={}
    for f in sorted((root(m)/'INFER').glob('*.jsonl')):
        for x in lines(f):
            assert x['status']=='terminal'
            key=x['content_request_id'];assert key not in requests
            requests[key]=(x['raw_output'],x['finish_reason'])
    assert set(members.values())==requests.keys() and len(members)==len(requests)==82707
    for d in ds:
        L=lock(d);meta=info(L);names=meta[2];allowed=set(names);canon={v:k for k,v in names.items()}
        seen=set()
        for role in ('pilot','target','reserve'):
            inv,sc,h=mat(L,d,role,m,meta)
            assert not seen.intersection(sc)
            seen.update(sc)
            ct=collections.Counter()
            for label,instances in inv.items():
                for ii in instances:
                    raw,stop=requests[members.pop((d,role,ii))]
                    ss=score(parse_label_accept_fence(raw,allowed),canon[label])
                    assert ss==sc[ii],(m,d,ii)
                    ct[(ss.status,ss.invalid_reason,ss.form,stop)]+=1
            for (status,why,form,stop),n in ct.items():
                counts.append(dict(model=m,dataset=d,role=role,status=status,invalid_reason=why,form=form,finish_reason=stop,n=n))
            files.append(dict(model=m,dataset=d,role=role,records=len(sc),sha256=digest(sf(m,d,role)),dataset_lock=L['dataset_lock_hash']))
        audit.append(dict(model=m,dataset=d,requests=len(seen),K=len(meta[0]),Ke=len(meta[3])))
    assert not members
    print('reparsed',m,flush=True)
save('score_files.csv',files);save('all_outcomes.csv',counts)
assert sum(x['requests'] for x in audit)==330828
js('integrity.json',dict(archive=sha,run_lock=rid,committed_hashes=len(manifest),scores=len(files),reparsed=330828,disagreements=0,panels=audit,versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__)))

