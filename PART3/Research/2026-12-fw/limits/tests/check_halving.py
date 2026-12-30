"""Recompute HALVE with 60 decimal digits, original FW weights by subtraction."""
from pathlib import Path
import csv
from collections import defaultdict
from high_precision import problem, dot, sq, diff, scale, mp, R, tiny
from halving import solve, simplex_lmo


def basic_tests():
    g = lambda x: [1.,0.]
    a = solve([1,0],g,simplex_lmo,1.,1.,1.,0.,budget=1)
    assert a.queries==1 and not a.terminated and a.x==[1,0] and a.certificate==1
    a = solve([0,1],g,simplex_lmo,1.,1.,1.,0.)
    assert a.queries==1 and a.terminated and a.certificate==0
    a = solve([1,0],g,simplex_lmo,.01,0.,1.,0.)
    assert a.queries==2 and a.terminated and a.restarts==0
    # Deliberately bad first restart must keep the previous incumbent.
    a = solve([.5001,.4999],lambda x:x,simplex_lmo,1.,0.,1.,0.,budget=3)
    assert a.queries==3 and a.restarts==1 and a.certificate < .0001 and min(a.x)>.49
    try:
        solve([1,0],g,simplex_lmo,1.,1.,1.,0.,m_init=0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero initial width")


def independent(name, initial_width, eps):
    x,fun,L0,L1,gamma,off = problem(name)
    I = range(len(x))
    entries=[]
    width=initial_width
    anchor=face=None
    restarts=0
    for calls in range(1,300002):
        h,g=fun(x)
        assert abs(sum(x)-1)<tiny and min(x)>=-tiny
        i=min(I,key=g.__getitem__)
        G=dot(g,x)-g[i]
        assert -tiny<=h<=G/gamma+tiny
        if face is None and all(abs(x[z])<tiny for z in off):
            face=calls
        while len(entries)<len(eps) and G/gamma<=eps[len(entries)]:
            entries.append((calls,restarts,width,face))
        if len(entries)==len(eps):
            return entries
        if anchor is not None and G<=anchor/2:
            anchor=None
        if anchor is not None and count==width:
            restarts+=1
            width*=2
            anchor=None
            if r:
                x=scale(diff(x,scale(start,r)),1/(1-r))
                continue
        if anchor is None:
            start,r,anchor,count=x,R(1),G,0
        d=[int(j==i)-x[j] for j in I]
        alpha=min(R(1),G/(mp.e*(L0+L1*mp.sqrt(sq(g)))*sq(d)))
        x=[v+alpha*u for v,u in zip(x,d)]
        r*=1-alpha
        count+=1
    raise AssertionError("budget exhausted")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    basic_tests()
    groups=defaultdict(list)
    with (Path(__file__).resolve().parents[1]/"data"/"halving.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["case"],int(row["m_init"])].append(row)
    mismatches=[]
    for (name,width),rows in groups.items():
        actual=independent(name,width,[R(r["eps"]) for r in rows])
        for row,val in zip(rows,actual):
            expected=tuple(int(row[k]) if row[k] else None for k in ("calls","restarts","limit","first_face"))
            if expected!=val:
                mismatches.append((name,width,row["eps"],expected,val))
    print("mp.dps",mp.dps,"series",len(groups),"rows",sum(map(len,groups.values())))
    print("Mismatches (case, m_init, tolerance, double, 60 digits)",len(mismatches))
    for item in mismatches:
        print(*item)
    assert len(groups)==64 and all(len(r)==5 for r in groups.values()) and not mismatches
