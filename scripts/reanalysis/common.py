from pathlib import Path
import sys,os,csv,json,hashlib,math,collections,itertools
from dataclasses import asdict
import numpy as np
import scipy
E=Path(os.environ['TACL_ARCHIVE']).resolve()
A=E/'cloud_full/artifacts'
R=A/'runs'
OUT=Path(os.environ.get('TACL_OUT','results'))
OUT.mkdir(parents=True,exist_ok=True)
from per_class_cert.eval import analysis as an
from per_class_cert.scoring import score,ScoreRow
from per_class_cert.parse import parse_label_accept_fence
from per_class_cert.stats import decision as de
from per_class_cert.stats.binomial import k_star,tau
from per_class_cert.eval.d01 import random_seed_for
def read(f):return json.loads(f.read_bytes())
def lines(f):
    with f.open('rb') as h:
        for l in h:yield json.loads(l)
def table(f):
    with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as fp:
        for blk in iter(lambda:fp.read(2**20),b''):h.update(blk)
    return h.hexdigest()
runlock=read(A/'run_lock.json')
rid=runlock['run_lock_sha256']
assert rid=='f9e4ce8766fe3428a17aadafe165498d62a964767e5def68bc4fa3b2ca4e2e01'
models=['Model0'+str(k) for k in range(1,5)]
ds=['CLINC150','BANKING77','MASSIVE_enUS','medmentions_full','redocred','maven']
def root(m):return R/('run_'+m+'_'+rid)
def lock(d):return read(A/'locks'/(d+'.lock.json'))
def sf(m,d,role):return root(m)/'PRIVATE_SCORES'/(d+'_'+role+'.jsonl')
def scores(m,d,role):
    return {x['instance_id']:ScoreRow(x['status'],x['hit'],x['parsed_label'],x['invalid_reason'],x['form'],x['stop_reason']) for x in lines(sf(m,d,role))}
def info(L):
    return an._projection_metadata(an.build_pilot_view(L))
def mat(L,d,role,m,meta):
    labels,mask,names,pilot=meta
    inv=pilot if role=='pilot' else an._hidden_inventory(L,list(pilot),role)
    sc=scores(m,d,role)
    return inv,sc,an._role_hits(inv,sc,names,role)
def rng(d,inv,h,role,phase,n,maxn):
    return an._prefix_counts(d,inv,h,role=role,phase=phase,replicates=range(1,n+1) if n else range(1),max_n=maxn,root_seed=20261210)

