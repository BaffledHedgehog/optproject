"""Appendix D. Run with the same objectives as experiments/penalty.py.

Compare both original choices with the corresponding block replacement.
For adaptive steps a block trial costs one extra objective value. The
fixed-parameter comparison uses no trial value for the step decision.
"""
from pathlib import Path
import math, json, csv, sys, argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "experiments"))
from penalty import Poisson, Diabetes, TAU, LIMIT


def run(P, rule, init, block, eps=1e-4):
    R = P.radius
    x = np.zeros(P.dim+1)
    y = x.copy()
    opt = np.append(P.opt, P.tstar)
    def val(v):
        return P.f(v[:-1],v[-1])
    F = val(x)
    Fstar = val(opt)
    # Verify the exposed vertices using the known solution only for diagnostics.
    V = np.zeros((2*P.dim+1,P.dim+1))
    V[1:,-1] = R
    V[1:P.dim+1,:-1] = R*np.eye(P.dim)
    V[P.dim+1:,:-1] = -R*np.eye(P.dim)
    scores = V @ np.append(P.grad(P.opt),TAU)
    active = np.isclose(scores,scores.min(),atol=2e-12,rtol=0)
    assert active.sum()==(2 if P.face else 1)
    assert np.min(scores[~active]-scores.min())>1e-4
    first = first_change = None
    low = -math.inf
    calls,M = 1,init
    q,width,steps,trials,changes=0.,1,0,0,0
    for k in range(LIMIT+1):
        p = P.grad(x[:-1])
        g = np.append(p,TAU)
        i = int(np.argmax(np.abs(p)))
        s = V[0 if abs(p[i])<=TAU else i+1+int(p[i]>0)*P.dim]
        d = s-x
        G = -(p@d[:-1]+TAU*d[-1])
        norm2 = d[:-1]@d[:-1]+d[-1]*d[-1]
        assert abs(G-(g@x-(V@g).min()))<1e-11
        low = max(low,F-G)
        U,h=F-low,F-Fstar
        assert -1e-12<=h<=U+1e-12 and U<=G+1e-12
        assert np.linalg.norm(x[:-1],1)<=x[-1]+1e-11 and x[-1]<=R+1e-11
        if first is None and U<=eps:
            first=k
        if G<=eps:
            return [P.name,R,rule,init,block or "off",first,k,calls,trials,changes,first_change,
                    f"{h:.11g}",f"{G:.11g}"]
        if rule=="VS":
            M=math.e*(P.L0+P.L1*math.sqrt(p@p+TAU**2))
        else:
            M/=2
        while True:
            alpha=min(1.,G/(M*norm2))
            full=alpha==1.
            raw=s.copy() if full else x+alpha*d
            # VS uses only the model and does not evaluate raw if it is replaced.
            if rule=="VS":break
            Fraw=val(raw)
            calls+=1
            if Fraw<=F-alpha*G+.5*M*alpha**2*norm2:break
            M*=2
            assert M<1e6
        xx=raw
        if block:
            q=(1-alpha)*q+alpha
            y=(1-alpha/q)*y+(alpha/q)*s
            steps+=1
            if steps==width and ((block=="full") or
                    (block=="first" and width==1) or
                    (block=="late" and width>1)) :
                trials+=1
                if rule=="VS":
                    v=y-x
                    accept=(P.L1**2*(v@v)<=1 and
                            -(g@v)-.5*M*(v@v)>=alpha*G-.5*M*alpha**2*norm2)
                else:
                    Fy=val(y)
                    calls+=1
                    accept=Fy<=Fraw
                if accept:
                    if np.linalg.norm(y-raw)>1e-12:
                        if first_change is None:first_change=k+1
                        changes+=1
                    xx=y.copy()
                    if rule=="BT":Fraw=Fy
            if steps==width:
                q,width,steps=0.,2*width,0
        if rule=="VS":
            Fraw=val(xx) # U monitoring, one value per accepted transition.
            calls+=1
        assert Fraw<=F-.5*alpha*G+3e-13
        x,F=xx,Fraw
    raise RuntimeError("threshold not reached")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"limits"/"data")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    reference=json.loads((ROOT/"results"/"penalty.json").read_text())["records"]
    rows=[]
    for r in reference:
        P=Diabetes(r["R"]) if r["problem"]=="Diabetes" else Poisson(int(r["problem"][-1]))
        for block in ("","full","first","late"):
            row=run(P,r["method"],r["init"],block)
            if not block:
                assert row[5:8]==[r['N_U'],r['N_G'],r['n_f_G']],(row,r)
            rows.append(row)
            print(*row[:11],flush=True)
    with (args.out/"penalty_blocks.csv").open("w",encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow("problem R method init block N_U N_G f_calls checks changes first_change h_end gap_end".split())
        writer.writerows(rows)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
