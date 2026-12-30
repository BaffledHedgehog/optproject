"""Appendix D, independent experiment, not a reconstruction of archived runs.

Run from anywhere with Python >= 3.10, numpy, scikit-learn.
Reads scikit-learn's bundled Diabetes table. No network, no side effects on import.
In the epigraph coordinate t every vertex used by the oracle is explicit.
CSV rows are summaries, not rounded simulation inputs.
"""
from pathlib import Path
import math
import csv
import json
import platform
from decimal import Decimal as D, localcontext
import numpy as np
import sklearn
from sklearn.datasets import load_diabetes

OUT = Path(__file__).resolve().parents[1] / "results"
TAU = 0.25
EPS = 1e-4
LIMIT = 300000


def verify(predicate, reason):
    if not predicate:
        raise ArithmeticError(reason)


class Poisson:
    """A=I_2. Both responses use one valid upper bound on C from (25)."""
    dim = 2
    radius = 1.0
    L0 = 9.0
    L1 = 1.0

    def __init__(self, y2):
        self.name = f"Pois4{y2}"
        self.y = np.array([4.0, y2])
        self.opt = np.array([1., 0.]) if y2 == 1 else np.array([.5, .5])
        self.tstar = 1.
        self.face = y2 == 4
        verify(1.0 + self.y @ self.y / 4 <= self.L0, "C")
        verify(0.25 < (4.-math.e)/2, "vertex case")

    def f(self, x, t):
        return 0.5 * (math.exp(x[0])+math.exp(x[1])-x@self.y)+TAU*t

    def grad(self, x):
        return 0.5*(np.exp(x)-self.y)


class Diabetes:
    """Bundled, scaled columns multiplied by sqrt(442); standardised target."""
    dim = 10
    L0 = 5.0
    L1 = 1.0

    def __init__(self, radius):
        self.name = "Diabetes"
        A, y = load_diabetes(return_X_y=True, scaled=True)
        m = len(y)
        verify(A.shape == (442, 10), "unexpected data shape")
        A = A * math.sqrt(m)
        y = (y-y.mean())/y.std(ddof=0)
        self.H = A.T @ A / m
        self.c = A.T @ y / m
        self.c0 = 0.5 * (y @ y) / m
        verify(0 < np.linalg.eigvalsh(self.H)[0] < np.linalg.eigvalsh(self.H)[-1] < self.L0,
               "positive Hessian or upper bound")
        self.radius = radius
        self.tstar = radius
        self.face = radius > 0.03
        u = np.zeros(10)
        if self.face:
            # Solve exactly along the candidate edge, then check global KKT.
            i,j = 2,8
            u[i] = (self.c[i]-self.c[j]+radius*(self.H[j,j]-self.H[i,j])) / (
                self.H[i,i]+self.H[j,j]-2*self.H[i,j])
            u[j] = radius-u[i]
            verify(0 < u[i] < radius, "interior of segment")
        else:
            u[2] = radius
        self.opt = u
        direct = np.linalg.norm(A@u-y)**2 / (2*m) + TAU*radius
        verify(abs(direct-self.f(u, radius))<1e-13, "quadratic form")

    def f(self, x, t):
        return self.c0+(0.5*(self.H@x)-self.c)@x+TAU*t

    def grad(self, x):
        return self.H@x-self.c


def simulate(P, method, init=1.):
    R = P.radius
    n = P.dim
    verts = np.zeros((2*n+1, n+1))
    verts[1:n+1, :n] = np.eye(n)*R
    verts[n+1:, :n] = -np.eye(n)*R
    verts[1:,n] = R
    Fstar = P.f(P.opt,P.tstar)
    gstar = np.append(P.grad(P.opt), TAU)
    scores = np.sort(verts@gstar)
    tau_star = (scores[1]-scores[0])/R
    verify(abs(gstar[:-1]@P.opt + TAU*P.tstar - scores[0]) < 1e-12, "optimality")
    verify((tau_star < 1e-12) == P.face, "strict or tied optimum")
    if P.face:
        verify(scores[2]-scores[0] > 1e-4, "edge separated")
    ell = -math.inf
    M = init
    x = np.zeros(n)
    t = 0.
    F = P.f(x,t)
    calls = 1
    N_U, N_G = None, None
    samples = []
    minlam = math.inf
    mink = None
    prevU = math.inf
    hist_bound = None
    for k in range(LIMIT+1):
        p = P.grad(x)
        norm = math.sqrt(p@p+TAU**2)
        i = int(np.argmax(np.abs(p)))
        m = abs(p[i])
        if m <= TAU:
            s = np.zeros(n)
            st = 0.
        else:
            s = np.zeros(n)
            s[i] = -math.copysign(R,p[i])
            st = R
        d = s-x
        dt = st-t
        d2 = d@d + dt*dt
        G = -(p@d+TAU*dt)
        h = F-Fstar
        verify(abs(G-(p@x+TAU*t-R*min(0.,TAU-m))) < 5e-14, "LMO")
        verify(np.abs(x).sum() <= t+2e-12 and -2e-12 <= t <= R+2e-12, "feasibility")
        ell = max(ell, F-G)
        U = F-ell
        verify(-2e-13 <= h <= U+2e-13 and U <= min(G,prevU)+2e-13, "bounds")
        prevU = U
        if G>0 and d2>0:
            lam = G/(2*norm*d2)
            if lam < minlam:
                minlam, mink = lam,k
            if m <= TAU:
                delta = TAU-m
            else:
                second = np.partition(np.abs(p), n-2)[n-2]
                delta = m-max(TAU,second)
            verify(lam+1e-11 >= delta/(4*R*norm), "sharp vertex bound")
        else:
            lam = None
        if k == 0:
            hist_bound = G
        verify(h <= hist_bound+5e-12, "factor estimate")
        first_u = N_U is None and U <= EPS
        if first_u:
            N_U = k
            calls_u = calls
        if N_G is None and G <= EPS:
            N_G = k
        if first_u or N_G is not None or k in (0,1,2,3,5,10,100,1000,10000,50000,100000):
            samples.append(dict(problem=P.name,R=R,method=method,init=init,k=k,h=h,G=G,U=U,
                                lambda_k=lam,step_product_bound=hist_bound,ell=ell,
                                f=F,t=t,x=" ".join(format(v,'.16g') for v in x)))
        if N_G is not None:
            break
        if method=="VS":
            M = math.e*(P.L0+P.L1*norm)
        elif method=="BT":
            M *= .5
        else:
            raise ValueError(method)
        while True:
            alpha = min(1., G/(M*d2))
            if alpha == 1.:
                xx,tt = s,st
            else:
                xx,tt = x+alpha*d,t+alpha*dt
            FF = P.f(xx,tt)
            calls += 1
            if method == "VS" or FF <= F-alpha*G+.5*M*alpha**2*d2:
                break
            M *= 2
            verify(M < 1e5, "backtracking")
        verify(FF <= F-alpha*G/2+1e-13, "decrease")
        verify(abs(alpha-min(1,2*lam*norm/M)) <= 1e-13, "lambda formula")
        hist_bound *= 1-alpha/2
        if P.name == "Pois44" and method == "VS":
            z = 1-t
            verify(abs(x[0]+x[1]-t)<3e-13 and abs(x[0]-x[1]) <= z+3e-13, "wedge")
            verify(.014*z <= alpha <= .22*z, "asymptotic step bounds")
        if P.name == "Pois44" and method == "BT":
            if k == 0:
                verify(alpha == min(1.,1.25/init) and M == init/2., "first trial")
            elif init <= 1.25:
                u, up = abs(x[0]-x[1]), abs(xx[0]-xx[1])
                verify(t == 1. and M == init, "accepted curvature on the edge")
                verify(abs(up-u+math.sqrt(math.e)*math.sinh(u/2)/M) < 2e-15, "edge dynamics")
            else:
                verify(M == init and alpha < .37 and 0 < 1-t <= .01, "strip near edge")
        x,t,F = xx,tt,FF
    verify(N_G is not None and 0 <= N_U <= N_G, "budget exceeded")
    result = dict(problem=P.name,R=R,method=method,init=init,L0=P.L0,L1=P.L1,
                  Fstar=Fstar,delta_star=tau_star,N_U=N_U,N_G=N_G,
                  saved=N_G-N_U,n_f_U=calls_u,n_f_G=calls,
                  min_lambda=minlam,min_k=mink,end_U=U,end_G=G,end_h=h,
                  product=hist_bound)
    if P.name=="Pois44" and method=="VS":
        b=math.sqrt(math.e)/2
        normstar=math.sqrt(2*(2-b)**2+TAU**2)
        mstar=math.e*(9+normstar)
        for key,actual,limit in [
                ("kG",k*G,mstar/2),("kU",k*U,mstar/2),
                ("kh",k*h,(2*mstar-b)/4),("klambda",k*lam,mstar/(2*normstar))]:
            result[key] = actual
            result[key+"_limit"] = limit
            verify(abs(actual/limit-1) < 0.003, key+" numerical convergence check")
    return result,samples



def verify_scalar_bt(init):
    """Independent scalar recurrence for Poisson (4,4), decimal arithmetic.

    Uses the proved M/2, M, M, ... sequence of accepted curvature estimates.
    Binary64 code above actually tests all proposed steps in Cartesian coordinates.
    This is a numerical cross-check, not an interval proof.
    """
    with localcontext() as ctx:
        ctx.prec = 60
        M, eps = D(str(init)), D("1e-4")
        z, u = D(1), D(0)
        delta = D("1.75")
        ell = D("-Infinity")
        nU = None
        beforeG, beforeU = D("Infinity"), D("Infinity")
        for k in range(LIMIT+1):
            xm, xp = (1-z-u)/2, (1-z+u)/2
            em, ep = xm.exp(), xp.exp()
            F = (ep+em)/2 - delta*(1-z)
            G = (delta-em/2)*z + (ep-em)*xp/2
            ell = max(ell, F-G)
            U = F-ell
            if nU is None and U <= eps:
                nU = k
            if G <= eps:
                return dict(N_G=k, N_U=nU, end_G=str(G), end_U=str(U),
                            min_previous_G=str(beforeG), min_previous_U=str(beforeU))
            beforeG, beforeU = min(beforeG, G), min(beforeU, U)
            d2 = ((1+u)**2+3*z*z)/2
            alpha = min(D(1), G/((M if k else M/2)*d2))
            z, u = z*(1-alpha), abs(u-alpha*(1+u))
        raise ArithmeticError("scalar BT budget exceeded")

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records, samples = [],[]
    for P in [Poisson(1),Poisson(4),Diabetes(.03),Diabetes(.4)]:
        for method in ("VS","BT"):
            row,rows = simulate(P,method)
            print(row,flush=True)
            samples.extend(rows)
            records.append(row)
    for init in (1.25, 1.26):
        row, rows = simulate(Poisson(4),"BT",init)
        decimal = verify_scalar_bt(init)
        verify((row["N_G"],row["N_U"]) == (decimal["N_G"],decimal["N_U"]),
               "scalar and Cartesian runs differ")
        row["decimal_check"] = decimal
        print(row, flush=True)
        records.append(row)
        samples.extend(rows)
    report = dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
                  epsilon=EPS, tau=TAU, limit=LIMIT, records=records)
    (OUT/"penalty.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (OUT/"penalty.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=samples[0].keys())
        writer.writeheader()
        writer.writerows(samples)


if __name__=="__main__":
    main()
