"""Model-tested reweighting of a block of Frank-Wolfe vertices.

Use Python 3, no dependencies. The endpoint trial never queries the objective,
the gradient or the linear oracle. The evaluator returns f-f* only to monitor
the two stopping tests and to check descent. A common shift of the values
has no effect on G or on U. Results are transition counts, not clock times.
"""
import argparse
import csv
import math
from pathlib import Path
from math import e, pi, sqrt, fsum, exp, expm1, atan2

TOLS = (1e-4, 1e-5, 1e-6, 1e-8, 1e-10)
RULES = ("FW", "BLOCK", "MASS", "AWAY")
BUDGET = 300000
OUT = Path(__file__).resolve().parents[1]/"data"
HEAD = "case rule eps N_h N_G N_U trials_G accepted_G on_face_G G_calls_oracle".split()


def dot(x, y):
    return fsum(a*b for a, b in zip(x, y))


def minus(x, y):
    return [a-b for a, b in zip(x, y)]


def norm2(x):
    return dot(x, x)


def combo(x, a, y):
    if a == 1:
        return list(y)
    return [(1-a)*v+a*q for v, q in zip(x, y)]


def relu(x):
    # Half of the population squared loss, N(0,I). Teacher (11/20,11/20,0).
    # Subtract f(x*) stably, using x0+x1=1-x2.
    t = 11/20
    r = sqrt(norm2(x))
    cross = sqrt(2*x[2]**2+(x[0]-x[1])**2)
    theta = atan2(cross, x[0]+x[1])
    sin_theta = cross/(sqrt(2)*r)
    if theta > 0.02:
        corr = sin_theta-theta*math.cos(theta)
    else:
        u = theta**2
        corr = theta*u*(1/3+u*(-1/30+u*(1/840-u/45360)))
    h = (norm2(minus(x,[.5,.5,0]))+2*(t-.5)*x[2])/4
    h -= sqrt(2)*t*r*corr/(2*pi)
    w = .5-t*cross/(2*pi*r*r)
    g = [w*a-(pi-theta)*b/(2*pi) for a,b in zip(x,[t,t,0])]
    return h, g


def quadratic(xstar, p, kind="quadratic"):
    def evaluate(x):
        d = minus(x, xstar)
        g = [a+b for a,b in zip(d,p)]
        value = norm2(d)/2
        # The linear parts are constant on the active face.
        value += fsum((b-p[0])*a for a,b in zip(d,p))
        if kind == "quadratic":
            return value,g
        beta = 2 if kind == "exp" else -1
        factor = exp(beta*value)
        return expm1(beta*value)/beta, [factor*v for v in g]
    return evaluate


def problems():
    init = [.2,.3,.5]
    for name,target,normal in (
            ("edge",[.5,.5,0],[-.5,-.5,0]),
            ("vertex",[1,0,0],[-1,0,0]),
            ("center",[1/3]*3,[1/3]*3)):
        yield name, init, quadratic(target,normal), 1,1,1,target
    target = [1/19,6/19,12/19,0]
    for name,u in [("cycle1",[-2/40,-1/40,3/40]),("cycle2",[-1/15,1/15,0])]:
        z = 1e-4
        x = [target[i]+z*(u[i]-1/3) for i in range(3)]+[z]
        yield name,x,quadratic(target,[0,0,0,1]),3/e-1,1,1,target
    yield "relu", init, relu,.5,1,1,[.5,.5,0]
    for kind in ("exp","concave"):
        target = [.1,.2,.3,.4,0]
        x = [.04,.05,.06,.05,.8]
        if kind=="exp":
            l1, gamma = 1+2*sqrt(5), 1
        else:
            l1, gamma = 4/sqrt(5), 2/(e*e-1)
        yield kind, x, quadratic(target,[0,0,0,0,1],kind),.1,l1,gamma,target


def run(problem, rule, budget, trace=None, record=None):
    name, initial, evaluate, l0, l1, gamma, target = problem
    n = len(initial)
    vertices = [[float(i==j) for j in range(n)] for i in range(n)]
    x = initial.copy()
    lower = -math.inf
    taken = 0
    tries = 0
    block_mass = 0.0
    y = [0.]*n
    width, length = 1, 0
    first_face = None
    h_hit, g_hit, u_hit = {}, {}, {}
    next_h = next_g = next_u = 0
    bound = math.inf
    for k in range(budget+1):
        h,g = evaluate(x)
        assert h >= -1e-14 and h <= bound + 2e-13*(1+abs(h)), (name,rule,k,h,bound)
        # One linear minimization over the entire simplex, ties by first index.
        i = min(range(n), key=g.__getitem__)
        s = vertices[i]
        d = minus(s,x)
        gap = -dot(g,d)
        assert gap+1e-13 >= gamma*h, (name,rule,k,gap,h)
        lower = max(lower,h-gap/gamma)
        U = h-lower
        assert h-2e-13 <= U <= gap/gamma+2e-13
        if first_face is None and all(x[i]==0 for i in range(n) if target[i]==0):
            first_face = k
        while next_h<len(TOLS) and h<=TOLS[next_h]:
            h_hit[TOLS[next_h]]=k
            next_h+=1
        while next_u<len(TOLS) and U<=TOLS[next_u]:
            u_hit[TOLS[next_u]]=k
            next_u+=1
        while next_g<len(TOLS) and gap/gamma<=TOLS[next_g]:
            g_hit[TOLS[next_g]]=(k,tries,taken,first_face,k+1)
            next_g+=1
        if record is not None:
            record.append((k,h,gap/gamma,U))
        if trace is not None and (k<10 or k in (15,31,63,127,255,511,1023,2047)
                or k==first_face or next_g==len(TOLS) or k==budget):
            trace.append([name,rule,k,f"{h:.12g}",f"{gap/gamma:.12g}",f"{U:.12g}",tries,taken])
        if next_g==len(TOLS) or k==budget:
            break
        assert gap>0 and min(x)>=-2e-15 and abs(fsum(x)-1)<5e-12
        M = e*(l0+l1*sqrt(norm2(g)))
        amax = 1.
        away = False
        if rule == "AWAY":
            # Requires the simplex coordinates. The support scan is additional.
            j = max((i for i in range(n) if x[i]>0), key=g.__getitem__)
            da = minus(x, vertices[j])
            ga = -dot(g,da)
            if ga>gap and x[j]<1:
                away,d,gap,amax = True, da, ga, x[j]/(1-x[j])
        dn = norm2(d)
        alpha = min(amax, gap/(M*dn))
        score = alpha*(gap-.5*M*alpha*dn)
        if away:
            if alpha == amax:
                base = [v/(1-x[j]) if i!=j else 0. for i,v in enumerate(x)]
            else:
                base = [v+alpha*q for v,q in zip(x,d)]
        else:
            base = combo(x,alpha,s)
        if rule in ("BLOCK","MASS"):
            length += 1
            block_mass = (1-alpha)*block_mass+alpha
            y = combo(y,alpha/block_mass,s)
            if ((rule=="BLOCK" and length==width) or
                    (rule=="MASS" and block_mass>=.5)):
                tries+=1
                delta = minus(y,x)
                normsq = norm2(delta)
                gain = -dot(g,delta)-.5*M*normsq
                if l1*l1*normsq<=1 and gain>=score:
                    base,score=y,gain
                    taken+=1
                width = width*2 if rule=="BLOCK" else 1
                block_mass,length=0.,0
        bound = h-score
        x = base
    rows = []
    for eps in TOLS:
        kg,tr,ac,fc,calls = g_hit.get(eps,(None,)*5)
        rows.append([name,rule,format(eps,".0e"),h_hit.get(eps),kg,u_hit.get(eps),tr,ac,fc,calls])
    return rows


def write_csv(path, head, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(head)
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--budget",type=int,default=BUDGET)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    data,trace=[],[]
    for task in problems():
        for rule in RULES:
            rows=run(task,rule,args.budget,trace)
            data.extend(rows)
            print(task[0],rule,"N_G",*[r[4] for r in rows],flush=True)
    write_csv(args.out/"blocks.csv", HEAD, data)
    write_csv(args.out/"blocks_trace.csv",
              "case rule k h G_over_gamma U trials accepted".split(),trace)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
