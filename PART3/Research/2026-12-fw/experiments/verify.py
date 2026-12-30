"""Verify the current results, or recompute them in an isolated temporary directory."""
import csv, json
from pathlib import Path
import math
import argparse, sys, shutil, tempfile, subprocess
root=Path(__file__).resolve().parents[1]
def check(folder):
    def table(name):
        with (folder/(name+".csv")).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
    def require(ok,label):
        if not ok: raise ArithmeticError(label)
        print('OK',label)
    cuts=table("cuts")
    def steps(area,typ,tol):
        return [int(t['N_G'] or 0) for t in cuts if t['set']==area and t['rule']==typ and float(t['tol'])==tol]
    require([steps(s,'vs',1e-4) for s in ('disk','ellipse','square','right','left','shifted')]==
            [[9,13],[9,13],[45319,45326,47],[9,13],[18572,18579,57],[15,15]],'Table 1, all VS first hits and two edge starts')
    require([steps(s,'open',1e-4)[:2] for s in ('disk','ellipse','square','right','left','shifted')]==
            [[28,14],[9,4],[6668,6668],[28,14],[2088,2088],[1,1]],'Table 1, open loop')
    trace=table('cuts_trace')
    def paths(shape):
        return [{k:v for k,v in row.items() if k!='set'} for row in trace if row['set']==shape]
    require(paths('disk')==paths('right'),'right cut leaves recorded data unchanged')
    require(steps('left','vs',1e-8)[-1]==134 and steps('square','vs',1e-8)[-1]==105,'edge starts, tolerance 1e-8')
    for row in trace:
        if row['rule']!='vs':continue
        h,B,C=(float(row[k]) for k in ('h','B','C'))
        assert h-1e-12<=C<=B+1e-12
    disk=[row for row in trace if row['set']=='disk' and row['rule']=='vs' and row['start']=='1']
    bound=float(disk[0]['B'])
    for row in disk[:17]:
        grad=.5/(1+float(row['h']))
        alpha=min(1.,.5*grad/(math.e*(.5+1.5*grad)))
        bound*=1-.75*alpha/2
    require(abs(bound-.3200)<5.01e-5 and abs(float(disk[17]['B'])-.06082)<5.01e-6,'historical product and bound with fixed lambda')
    tri=table('simplex_summary')
    require([int(t['N_G']) for t in tri]==[5,23137,95,38981,23181,60623,88477,94076] and
        [int(t['N_h']) for t in tri[:3]]==[5,20632,33] and all(t['N_U']==t['N_G'] for t in tri),'Tables 2 and 3, hitting times')
    ends={t['run']:t for t in table("simplex_trace") if t['k']=='100000'}
    err=max(abs(float(ends[t['run']][q])/float(t[c])-1) for t in tri if t['run'] in ends
            for q,c in [('kG','lim_kG'),('kh','lim_kh'),('k_lambda','lim_klambda')])
    require(len(ends)==6 and err<.002,'6 symmetric runs, relative errors below 0.2% at step 100000')
    end=[t for t in table('edge') if t['k']=='1000000']
    require(len(end)==3 and all(1.65114<float(t['kh'])<1.65116 and abs(float(t['lim_kh'])-1.651312)<1e-7
            for t in end),'asymmetric edge, three starts at step 1000000')
    relu=table("relu_hits")
    require([int(t['N_gap']) for t in relu if t['set']=='square' and t['rule']=='VS']==[96,141,187,57,80,103] and
            'All interval checks passed.' in (folder/'relu_certificate.txt').read_text(encoding="utf-8"),'ReLU, first hits and integer interval certificate')
    pen=json.loads((folder/'penalty.json').read_text(encoding="utf-8"))['records']
    require([(r["N_G"],r["N_U"]) for r in pen]==[(68,68),(1,1),(145155,145155),(6,6),(4,4),(1,1),(10817,10817),(654,653),(9,9),(6190,6190)],'Appendix D, Poisson and Diabetes')
    require(all(t['N_G']==t['decimal_check']['N_G'] and t['N_U']==t['decimal_check']['N_U'] for t in pen[-2:]),'60-digit Poisson threshold checks')

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--rerun',action='store_true',help='rerun in a separate directory, then check the new results')
    if sys.flags.optimize:raise SystemExit('Run without -O')
    check(root/'results')
    if args.parse_args().rerun:
        with tempfile.TemporaryDirectory() as d:
            child=Path(d)
            shutil.copytree(root/'experiments',child/'experiments')
            (child/'paper').mkdir()
            (child/'results').mkdir()
            for name in ['cuts','simplex','edge','relu','relu_interval','penalty']:
                print('Running',name,flush=True)
                subprocess.run([sys.executable,str(child/'experiments'/(name+'.py'))],check=True,cwd=child,stdout=subprocess.DEVNULL)
            check(child/'results')
            for path in sorted((root/'results').glob('*')):
                exact=path.read_bytes()==(child/'results'/path.name).read_bytes()
                print('identical' if exact else 'differs in bytes (check platform/roundoff)', path.name)
