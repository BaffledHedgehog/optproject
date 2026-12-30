"""Model-tested variant of halving. Pure Python. Count all trial queries.

Use .last for the last accepted iterate and .best for the smallest gap among
accepted points. Termination by tolerance refers only to accepted points.
A zero trial gap is accepted immediately, as in the theorem.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from math import e, sqrt, fsum, isfinite
from pathlib import Path
from halving import simplex_lmo


@dataclass
class State:
    x: list
    g: list
    s: list
    gap: float
    M: float


@dataclass
class ProbeResult:
    best: list
    certificate: float
    last: list
    last_certificate: float
    queries: int
    trial_queries: int
    accepted_queries: int
    failures: int
    replacements: int
    width: int
    terminated: bool


def probe(x0,gradient,lmo,L0,L1,gamma,tol,budget=300001,m_init=1,observe=None):
    if not (0 < gamma <= 1 and L0 > 0 and L1 >= 0 and tol >= 0 and
            isinstance(m_init,int) and m_init >= 1 and isinstance(budget,int) and budget >= 1):
        raise ValueError("Check gamma, smoothness constants, tolerance, budget and m_init")
    width = m_init
    spent = trial = accepted = changes = failures = 0

    def request(x,is_trial=False):
        nonlocal spent,trial
        assert spent<budget
        spent+=1
        trial+=int(is_trial)
        g=list(gradient(x))
        s=list(lmo(g))
        if not (len(s)==len(g)==len(x)>0):
            raise ValueError("Incompatible oracle dimensions")
        G=fsum((v-w)*a for v,w,a in zip(x,s,g))
        if not isfinite(G) or G < -1e-12*(1+fsum(abs(a*(v-w)) for v,w,a in zip(x,s,g))):
            raise ArithmeticError("Invalid gap")
        return State(x,g,s,max(0.,G),e*(L0+L1*sqrt(fsum(a*a for a in g))))

    def step(state):
        d2=fsum((s-v)**2 for v,s in zip(state.x,state.s))
        a=min(1.,state.gap/(state.M*d2))
        return [(1-a)*v+a*s for v,s in zip(state.x,state.s)],a,a*(state.gap-.5*a*state.M*d2)

    def test(old,candidate,score):
        ds=[v-w for v,w in zip(candidate.x,old.x)]
        d2=fsum(v*v for v in ds)
        A=-fsum(a*d for a,d in zip(old.g,ds))-.5*old.M*d2
        return L1*L1*d2<=1 and A>=score

    def accept(point,score):
        nonlocal last,best,accepted
        last=point
        accepted+=1
        if best is None or point.gap<best.gap:
            best=point
        if observe:
            observe(spent,point.x,point.gap/gamma,trial,accepted,failures,changes,width,score)

    def output():
        return ProbeResult(best.x,best.gap/gamma,last.x,last.gap/gamma,spent,trial,accepted,
                           failures,changes,width,best.gap/gamma<=tol)

    last=best=None
    accept(request(list(x0)),0.)
    while spent<budget and best.gap/gamma>tol:
        threshold=last.gap/2
        q,full=0.,False
        for i in range(1,width+1):
            if spent>=budget:
                return output()
            xx,a,score=step(last)
            q=(1-a)*q+a
            full=full or a==1.
            if not full:
                y=last.s.copy() if i==1 else [(1-a/q)*w+(a/q)*v for w,v in zip(y,last.s)]
            b=request(xx)
            if b.gap<=threshold:
                accept(b,score)
                break
            if i<width:
                accept(b,score)
                if best.gap/gamma<=tol:
                    return output()
                continue
            failures+=1
            if not full:
                if spent==budget:
                    return output()
                v=request(y,True)
                base,count=v.gap,0
                while v.gap>b.gap:
                    if count==width:
                        break
                    if spent==budget:
                        return output()
                    v=request(step(v)[0],True)
                    count+=1
                    if v.gap<=base/2:
                        count,base=0,v.gap
                if v.gap==0 or (v.gap<=b.gap and test(last,v,score)):
                    b=v
                    changes+=1
            width*=2
            accept(b,score)
    return output()


def bench(task,width,eps,budget):
    name,initial,evaluate,l0,l1,gamma,target=task
    prev=float("inf")
    data=[]
    face=None

    def inspect(k,x,cert,trial,accepted,failures,changes,m,score):
        nonlocal prev,face
        h=evaluate(x)[0]
        assert h>=-1e-12 and h<=cert+1e-11 and h<=prev-score+1e-12
        assert abs(fsum(x)-1)<1e-11 and min(x)>=-1e-12
        prev=h
        if face is None and all(x[i]==0 for i,v in enumerate(target) if v==0):
            face=k
        while len(data)<len(eps) and cert<=eps[len(data)]:
            data.append((name,width,format(eps[len(data)],".0e"),k,trial,accepted,
                         failures,changes,m,face,f"{cert:.10g}"))

    result=probe(initial,lambda x:evaluate(x)[1],simplex_lmo,l0,l1,gamma,
                 eps[-1],budget=budget,m_init=width,observe=inspect)
    assert evaluate(result.best)[0]<=result.certificate+1e-11
    if result.terminated:
        assert data[-1][3]==result.queries and len(data)==len(eps)
    while len(data)<len(eps):
        data.append((name,width,format(eps[len(data)],".0e"))+(None,)*8)
    return data


if __name__=="__main__":
    from blocks import TOLS, OUT, write_csv, problems
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data=[]
    for task in problems():
        for width in (1,2,4,8,16,32,64,128):
            rows=bench(task,width,TOLS,300001)
            data.extend(rows)
            print(task[0],width,*[r[3] for r in rows],flush=True)
    write_csv(args.out/"probe.csv",
              "case m_init eps calls trial_queries accepted_points failures changes limit first_face certificate".split(),
              data)
