"""ReLU on a disk with expectation evaluated in closed form. Python 3.10+.

All iterates and oracle displacements are stored relative to w* = (2,0).
In a square, a zero gradient component selects the lower endpoint.
The stop rules are monitored on a common trajectory, with budgets counting
transitions. The line search alone requires values of f for the update.
"""
from pathlib import Path
from math import hypot, sin, cos, atan2, asin, sqrt, pi, e, copysign
from statistics import median
import csv

OUT = Path(__file__).resolve().parents[1] / "results"
TOLS = (1e-4, 1e-6, 1e-8)
LIMIT = 20_000
# name, horizontal radius, vertical radius, containing radius, L0, gamma
BOX = 1.8/sqrt(2)
SETS = (
    ("D05", .5, .5, .5, .5, 1.),
    ("D125", 1.25, 1.25, 1.25, .5, 1.),
    ("D18", 1.8, 1.8, 1.8, 1.01, .7),
    ("ellipse", 1.8, .9, 1.8, 1.01, .7),
    ("square", BOX, BOX, 1.8, 1.01, .7),
)
RULES = ("VS", "VS0", "BT", "open")
STARTS = ("up", "diag")

def correction(t):
    # sin(t)-t*cos(t), t-sin(t)*cos(t)
    if t >= 0.05:
        return sin(t)-t*cos(t), t-sin(t)*cos(t)
    p = t*t
    a = t*p*(1/3 + p*(-1/30 + p*(1/840 + p*(-1/45360 + p*(1/3991680-p/518918400)))))
    b = 2*t*p/3*(1+p*(-1/5+p*(2/105+p*(-1/945+p*(2/51975-2*p/2027025)))))
    return a, b

def model(z):
    x, y = z
    r = hypot(x+2, y)
    angle = atan2(abs(y), x+2)
    a, b = correction(angle)
    f = (x*x+y*y)/4 - r*a/pi
    gx = x/2 + b/pi
    gy = y/2 - copysign((y/r)**2/pi, y)
    return f, gx, gy

def vertex(name, a, b, gx, gy):
    if name == "square":
        return (-a if gx >= 0 else a), (-b if gy >= 0 else b)
    norm = hypot(a*gx, b*gy)
    return -a*a*gx/norm, -b*b*gy/norm

def trace(domain, start, rule):
    name, a, b, R, L0, gamma = domain
    tau = b if name == "square" else a*b/hypot(a,b)
    z = (0.,b) if start == "up" else (-tau,tau)
    C = (pi-asin(R/2)-R/2)/(2*pi)
    assert C >= gamma*(1/4 + .009/2)
    assert max(.5,2*R/(pi*(4-R*R))-.5) <= L0
    nu = 2*C*C
    Mprev = 1.
    ell = -float("inf")
    calls = 1 # initial objective (for monitored U, or for BT)
    min_lam, min_cos = float("inf"), float("inf")
    G0, prod, plprod = None, 1., 1.
    first_G, first_U, first_f = {}, {}, {}
    samples = []
    for k in range(LIMIT+1):
        x,y = z
        f,gx,gy = model(z)
        assert f >= 0 and C*(x*x+y*y) <= gx*x + gy*y + 2e-15
        norm = hypot(gx,gy)
        if norm > 0:
            sx,sy = vertex(name,a,b,gx,gy)
            dx,dy = sx-x,sy-y
            d2 = dx*dx+dy*dy
            G = -gx*dx-gy*dy
            lam = G/(2*norm*d2)
            rho = G/(norm*sqrt(d2))
            assert G >= gamma*f and norm*norm >= 2*nu*f
            assert lam+2e-14 >= min(a,b)/(8*R**2)
            assert rho+2e-14 >= min(a,b)/(2*R)
        else:
            assert f == 0
            G, lam, rho = 0., None, None
        ell = max(ell, f-G/gamma)
        U = f-ell
        if G0 is None:
            G0 = G/gamma
        new = False
        for tol in TOLS:
            for book, metric in ((first_G, G/gamma), (first_U,U), (first_f,f)):
                if tol not in book and metric <= tol:
                    book[tol] = (k,calls)
                    new = True
        done = G/gamma <= TOLS[-1] or k == LIMIT
        if k in (0,1,2,3,5,10,20,50,100,150,200,500,1000,5000,10000,20000) or new or done:
            samples.append(dict(set=name, start=start, rule=rule,k=k,x=x+2,y=y,
                       f=f, gap=G, G_over_gamma=G/gamma,U=U,
                       lambda_k=lam, cosine=rho, grad_norm=norm,
                       min_lambda_before=min_lam if k else None,
                       min_cosine_before=min_cos if k else None,
                       B=G0*prod if rule!="open" else None,
                       B_PL=G0*plprod if rule!="open" else None,
                       calls_with_U=calls))
        if done:
            break
        min_lam, min_cos = min(min_lam, lam), min(min_cos,rho)
        if rule == 'open':
            alpha = 2/(k+2)
        else:
            M = Mprev/2 if rule=='BT' else e*(L0+(norm if rule=='VS' else 0.))
            while True:
                alpha = min(1.,G/(M*d2))
                if rule!='BT':
                    break
                fp=model((x+alpha*dx,y+alpha*dy))[0]
                calls += 1
                if fp <= f-alpha*G+.5*M*alpha**2*d2:
                    break
                M*=2
                assert M <= 4
            Mprev = M
            prod *= (1-gamma*alpha/2)
            eta = gamma*alpha/2
            if alpha < 1:
                eta=max(eta, nu*rho**2/M)
            assert 0<eta<=1
            plprod *= (1-eta)
            assert abs(alpha-min(1.,2*lam*norm/M)) <= 2e-15
        z = (x+alpha*dx, y+alpha*dy)
        if rule!='BT':
            calls += 1
        if rule!='open':
            fp = model(z)[0]
            assert fp <= f*(1-eta) + 1e-13*f
            assert fp <= G0*plprod*(1+1e-12)
    rows=[]
    for tol in TOLS:
        ng, fg=first_G.get(tol,(None,None))
        nu_, fu=first_U.get(tol,(None,None))
        nf=first_f.get(tol,(None,None))[0]
        rows.append(dict(set=name,start=start,rule=rule,tolerance=tol,
                         N_gap=ng, N_U=nu_, N_loss=nf, N_fun_with_U=fu,
                         N_fun_gap_only=fg if rule=="BT" else 0,
                         N_grad_gap=ng+1 if ng is not None else LIMIT+1))
    return rows,samples

def output(name, rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep the numerical checks enabled")
    OUT.mkdir(exist_ok=True,parents=True)
    table, points = [], []
    expected = {'VS':(49.5,72,95), 'VS0':(46,69,92), 'BT':(3.5,4,4)}
    for rule in RULES:
        for domain in SETS:
            for start in STARTS:
                rows,samples=trace(domain,start,rule)
                table.extend(rows)
                points.extend(samples)
        for t in TOLS:
            subset = [r for r in table if r["rule"]==rule and r["tolerance"]==t]
            ng = [r["N_gap"] for r in subset]
            nu = [r["N_U"] for r in subset]
            med = lambda a: median(a) if None not in a else 'cap'
            assert ng == nu
            if rule == 'open':
                assert sum(n is not None for n in ng) == (4 if t==1e-4 else 0)
            else:
                assert med(ng) == expected[rule][TOLS.index(t)]
            if t==1e-8 and rule in ('VS','BT'):
                assert ng[4::2] == ([103,93,187] if rule=='VS' else [4,33,7])
                assert med([r["N_fun_with_U"] for r in subset]) == (96 if rule=='VS' else 8)
            print(rule,t,ng,med(ng),nu,med(nu),'f_with_U:',med([r["N_fun_with_U"] for r in subset]))
    output("relu_hits.csv",table)
    output("relu_paths.csv",points)

if __name__=="__main__":
    main()
