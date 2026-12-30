"""Fixed 48-case grid. Only Python's standard library. Query counts include start."""
import argparse
import csv
from math import sqrt, fsum
from pathlib import Path
from statistics import median
import blocks, halving, probe

DIM=32
BUDGET=50001
TOL=1e-6
WIDTHS=(1,8,32)
STANDARD=('FW','BLOCK','MASS','AWAY')
HEAD="active weights margin start method m_init calls censored first_face".split()


def normalize(x):
    return [v/fsum(x) for v in x]


def tasks():
    n=DIM
    for m in (2,4,8,16):
        for kind in ("uniform","ramp"):
            pi=normalize([1]*m if kind=="uniform" else list(range(1,m+1)))
            for delta in (1.,.01,.0001):
                target=pi+[0.]*(n-m)
                p=[0.]*m+[delta]*(n-m)
                def evaluate(x,p=p,target=target):
                    r=[w-v for w,v in zip(x,target)]
                    return (fsum(v*(a+.5*v) for v,a in zip(r,p)),[v+a for v,a in zip(r,p)])
                for label in ('broad','near'):
                    if label=='broad':
                        x=normalize([1+(11*j+7)%31 for j in range(n)])
                    else:
                        z=1e-4
                        x=[(1-z)*w for w in pi]+[z/(n-m)]*(n-m)
                    yield (m,kind,delta,label),(label,x,evaluate,1.,1/sqrt(n-m),1.,target)


def run(out):
    blocks.TOLS=(TOL,)
    with out.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(HEAD)
        for key,task in tasks():
            costs=[]
            for method in STANDARD:
                r=blocks.run(task,method,BUDGET-1)[0]
                cost=r[-1]
                face=None if r[-2] is None else 1+r[-2]
                writer.writerow(key+(method,None,cost,int(cost is None),face))
                costs.append(cost)
            for width in WIDTHS:
                for method,runner in (("HALVE",halving.bench),("PROBE",probe.bench)):
                    r=runner(task,width,[TOL],BUDGET)[0]
                    cost=r[3]
                    face=r[6] if method=="HALVE" else r[9]
                    writer.writerow(key+(method,width,cost,int(cost is None),face))
                    costs.append(cost)
            stream.flush()
            print(*key,*costs,flush=True)


def summarize(path):
    with path.open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==480
    lookup={}
    for row in rows:
        key=tuple(row[k] for k in HEAD[:4])
        method=row['method']+row['m_init']
        data=lookup.setdefault(method,{})
        assert key not in data
        data[key]=int(row['calls']) if row['calls'] else BUDGET+1
        assert (data[key]==BUDGET+1)==int(row['censored'])
    print("Censored costs count as",BUDGET+1,"for comparisons only.")
    print("method n_censored median min max mean_capped  wins/ties/losses vs BLOCK then AWAY")
    for group in ('all','broad','near'):
        print(group)
        for label,values in lookup.items():
            items={k:c for k,c in values.items() if group=='all' or k[-1]==group}
            costs=list(items.values())
            assert len(costs)==(48 if group=='all' else 24)
            compare=[]
            for ref in ('BLOCK','AWAY'):
                a=[c-lookup[ref][k] for k,c in items.items()]
                compare.append('/'.join(map(str,(sum(x<0 for x in a),a.count(0),sum(x>0 for x in a)))))
            def capped(x):
                return x if x<=BUDGET else '>'+str(BUDGET)
            print(label,costs.count(BUDGET+1),capped(median(costs)),min(costs),capped(max(costs)),
                  f'{sum(costs)/len(costs):.1f}',*compare)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=blocks.OUT)
    parser.add_argument("--summary-only",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    path=args.out/"simplex_grid.csv"
    if not args.summary_only:
        run(path)
    summarize(path)
