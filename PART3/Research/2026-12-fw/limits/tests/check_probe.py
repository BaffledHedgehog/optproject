"""Cross-check PROBE against a 60-digit implementation with direct subtraction."""
from pathlib import Path
from collections import defaultdict
import csv
from high_precision import problem, dot, sq, diff, scale, mp, R, tiny
from halving import simplex_lmo
from probe import probe


def independent(name, width, eps):
    x,fun,L0,L1,gamma,off=problem(name)
    I=range(len(x))
    seen=[]
    calls=trial=accepted=failures=changes=0
    face=None

    def request(x,is_trial=False):
        nonlocal calls,trial
        calls+=1
        trial+=int(is_trial)
        assert calls<=300001
        h,g=fun(x)
        assert abs(sum(x)-1)<tiny and min(x)>=-tiny
        i=min(I,key=g.__getitem__)
        G=dot(g,x)-g[i]
        assert -tiny<=h<=G/gamma+tiny
        M=mp.e*(L0+L1*mp.sqrt(sq(g)))
        d=[int(j==i)-x[j] for j in I]
        return x,G,g,M,d

    def next_state(old,temp=False):
        x,G,g,M,d=old
        alpha=min(R(1),G/(M*sq(d)))
        return request([v+alpha*dv for v,dv in zip(x,d)],temp),alpha

    def record(u):
        nonlocal face,accepted
        accepted+=1
        if face is None and all(abs(u[0][j])<tiny for j in off):
            face=calls
        while len(seen)<len(eps) and u[1]/gamma<=eps[len(seen)]:
            seen.append((calls,trial,accepted,failures,changes,width,face))

    u=request(x)
    record(u)
    while len(seen)<len(eps):
        start,G0=u[:2]
        r=R(1)
        for k in range(width):
            b,alpha=next_state(u)
            r*=1-alpha
            success=b[1]<=G0/2
            if not success and k+1==width:
                failures+=1
                if r:
                    y=scale(diff(b[0],scale(start,r)),1/(1-r))
                    if width==1:
                        # The normalized combination is exactly the first oracle
                        # vertex. Subtraction alone can give a spurious positive
                        # gap of about 10^-60 there, changing the G=0 decision.
                        j0=min(I,key=u[2].__getitem__)
                        vertex=[R(int(i==j0)) for i in I]
                        assert max(map(abs,diff(y,vertex)))<tiny
                        y=vertex
                    v=request(y,True)
                    while v[1]>b[1]:
                        v0=v[1]
                        for _ in range(width):
                            v,_=next_state(v,True)
                            if v[1]<=max(v0/2,b[1]):
                                break
                        else:
                            break
                    def model(p):
                        d=diff(p[0],u[0])
                        return dot(u[2],d)+u[3]*sq(d)/2
                    if v[1]<=0 or (v[1]<=b[1] and L1**2*sq(diff(v[0],u[0]))<=1 and model(v)<=model(b)):
                        b=v
                        changes+=1
                width*=2
            u=b
            record(u)
            if success or len(seen)==len(eps):
                break
    return seen


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    for budget in range(1,64):
        result=probe([.5001,.4999],lambda x:x,simplex_lmo,1.,0.,1.,0.,budget=budget)
        assert result.queries==budget and result.last_certificate<.001
        assert abs(sum(result.last)-1)<1e-14
        assert result.certificate<=result.last_certificate
    a=probe([1,0],lambda x:[1,0],simplex_lmo,.01,0.,1.,0.)
    assert a.queries==2 and a.terminated and a.failures==0
    groups=defaultdict(list)
    with (Path(__file__).resolve().parents[1]/"data"/"probe.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["case"],int(row["m_init"])].append(row)
    mismatches=[]
    for (name,width),rows in groups.items():
        actual=independent(name,width,[R(r["eps"]) for r in rows])
        for row,val in zip(rows,actual):
            fields=("calls","trial_queries","accepted_points","failures","changes","limit","first_face")
            expected=tuple(int(row[k]) if row[k] else None for k in fields)
            if expected!=val:
                mismatches.append((name,width,row["eps"],expected,val))
    print("mp.dps",mp.dps,"series",len(groups),"rows",sum(map(len,groups.values())))
    print("Mismatches (case, m_init, tolerance, double, 60 digits)",len(mismatches))
    for item in mismatches:
        print(*item)
    assert len(groups)==64 and all(len(r)==5 for r in groups.values()) and not mismatches
