"""Full local CPU replay. Pass .../local_evidence/r1_2 as argument; choose a NEW output folder."""
from pathlib import Path
import os,sys,subprocess
if len(sys.argv)!=3:raise SystemExit('Usage: python -B run_all.py PATH_TO_r1_2 NEW_OUTPUT_DIRECTORY')
if not __debug__:raise SystemExit('Please run without -O; checks must be enabled.')
os.environ['TACL_ARCHIVE']=str(Path(sys.argv[1]).resolve(strict=True))
dest=Path(sys.argv[2]).resolve()
if Path(os.environ['TACL_ARCHIVE']) in (dest,*dest.parents):raise SystemExit('Select a separate output directory.')
dest.mkdir(parents=True,exist_ok=False)
os.environ['TACL_OUT']=str(dest/'results')
os.environ['OPENBLAS_NUM_THREADS']='1'
for stage in ['audit.py','plan.py main','evaluate.py main','plan.py tau30','evaluate.py tau30','independent_check.py','diagnosis.py','allocation_identity.py','summarize.py']:
    f,*opts=stage.split()
    subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve().parent/f),*opts],cwd=dest,check=True)
import json
iy=json.loads((dest/'results/independent_check.json').read_text(encoding='utf-8'))
assert all(x['all_changes']==0 and x['max_err_jeff_probability']<1e-9 and x['max_err_finite']<1e-9 and x['max_loss_vs_forward_optimum']<1e-8 for x in iy.values())
print('Replay and analytic checks complete.')

