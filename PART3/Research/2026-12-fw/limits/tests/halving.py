"""Gap-halving restart for Frank-Wolfe with one linear minimization per query.

Run as a script for the simplex benchmarks. Import solve() for the algorithm.
Inputs and outputs are ordinary sequences of real numbers. No matrix library,
objective values, decomposition, or face identification test is needed.
The valid domain, smoothness constants and gamma are supplied by the caller.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from math import e, fsum, isfinite, sqrt
from pathlib import Path


@dataclass
class Result:
    x: list
    certificate: float
    queries: int
    restarts: int
    width: int
    terminated: bool


def solve(x0, gradient, lmo, L0, L1, gamma, tol, budget=300001, m_init=1, observe=None):
    """Stop at G/gamma <= tol or budget; return point with smallest seen gap.

    One query means gradient(x) followed by lmo(g), returning a minimizing
    vertex. The optional observer receives (index, current x, G/gamma,
    restarts, current limit, is_restart); it should not mutate the inputs.
    The observer does not enter the update or the stopping test.
    """
    if not (0 < gamma <= 1 and L0 > 0 and L1 >= 0 and tol >= 0 and
            isinstance(m_init, int) and m_init >= 1 and isinstance(budget, int) and budget >= 1):
        raise ValueError("Check gamma, smoothness constants, tolerance, budget and m_init")
    x = list(x0)
    if not x:
        raise ValueError("A nonempty starting point is required")
    n = len(x)
    best = float("inf")
    length = restarts = 0
    q, width, fresh, full = 0., m_init, False, False
    for j in range(1, budget+1):
        g = list(gradient(x))
        s = list(lmo(g))
        if len(g) != n or len(s) != n:
            raise ValueError("Incompatible oracle dimensions")
        d = [v-u for u, v in zip(x, s)]
        gap = -fsum(v*w for v,w in zip(g,d))
        if not isfinite(gap):
            raise ArithmeticError("Non-finite gap")
        if gap < -1e-12*(1+fsum(abs(v*w) for v,w in zip(g,d))):
            raise ArithmeticError("Negative gap; check feasibility and linear minimization")
        gap = max(0.,gap)
        if observe is not None:
            observe(j,x,gap/gamma,restarts,width,fresh)
        if gap < best:
            best, incumbent = gap, x.copy()
        if best/gamma <= tol or j == budget:
            return Result(incumbent,best/gamma,j,restarts,width,best/gamma<=tol)
        fresh = False
        if length == 0 or gap <= level/2:
            q, length, full, level = 0., 0, False, gap
        elif length == width:
            width *= 2
            restarts += 1
            q, length = 0., 0
            if not full:
                x, fresh = y, True
                continue
            # r=0, so y=x and this query can be reused.
            full, level = False, gap
        M = e*(L0 + L1*sqrt(fsum(v*v for v in g)))
        alpha = min(1.,gap/(M*fsum(v*v for v in d)))
        full = full or alpha == 1.
        q = (1-alpha)*q+alpha
        if not full:
            beta = alpha/q
            y = s.copy() if length == 0 else [(1-beta)*u+beta*v for u,v in zip(y,s)]
        x = s.copy() if alpha == 1 else [(1-alpha)*u+alpha*v for u,v in zip(x,s)]
        length += 1


def simplex_lmo(g):
    i = min(range(len(g)),key=g.__getitem__)
    s = [0.]*len(g)
    s[i] = 1.
    return s


def bench(task, width, eps, budget):
    name, initial, evaluate, l0, l1, gamma, target = task
    out=[]
    peak=1.
    previous=None
    on_face=None
    def inspect(k,x,cert,restarts,m,fresh):
        nonlocal peak,previous,on_face
        h = evaluate(x)[0]
        if fresh and previous>0:
            peak=max(peak,cert/previous)
        previous=cert
        assert h>=-1e-12 and h<=cert+1e-11
        assert min(x)>=-1e-13 and abs(fsum(x)-1)<1e-11
        if on_face is None and all(x[i]==0 for i,v in enumerate(target) if v==0):
            on_face=k
        while len(out)<len(eps) and cert<=eps[len(out)]:
            out.append((name,width,format(eps[len(out)],".0e"),k,restarts,m,on_face,
                        f"{cert:.10g}",f"{peak:.9g}"))
    res = solve(initial, lambda x:evaluate(x)[1], simplex_lmo, l0, l1, gamma,
                eps[-1], budget=budget, m_init=width, observe=inspect)
    assert evaluate(res.x)[0] <= res.certificate+1e-11
    if res.terminated:
        assert out[-1][3]==res.queries and len(out)==len(eps)
    while len(out)<len(eps):
        out.append((name,width,format(eps[len(out)],".0e"))+(None,)*6)
    return out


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
    write_csv(args.out/"halving.csv",
              "case m_init eps calls restarts limit first_face certificate max_restart_ratio".split(),
              data)
