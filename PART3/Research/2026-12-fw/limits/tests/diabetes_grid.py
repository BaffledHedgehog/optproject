"""Appendix D, deterministic sensitivity over 100 radii, no fitted reference solution.

The stopping tolerances are on the full Frank-Wolfe gap and the accumulated
bound, not estimates of out-of-sample risk. Uses scikit-learn's bundled data.
"""
import argparse
import csv
from math import log2,ceil
from statistics import median
from pathlib import Path
import numpy as np
from sklearn.datasets import load_diabetes

MODES=("off","full","first","late","screen")
LIMIT=300_000
TOL=1e-4


def model():
    A,y=load_diabetes(return_X_y=True,scaled=True)
    m=len(y)
    assert (m,A.shape[1])==(442,10)
    A=A*np.sqrt(m)
    y=(y-y.mean())/y.std(ddof=0)
    H=A.T@A/m
    c=A.T@y/m
    c0=.5*(y@y)/m
    assert 0<np.linalg.eigvalsh(H).min()<=np.linalg.eigvalsh(H).max()<5
    def objective(x):
        return c0+(.5*(H@x[:-1])-c)@x[:-1]+.25*x[-1]
    def gradient(x):
        g=np.empty(11)
        g[:-1]=H@x[:-1]-c
        g[-1]=.25
        return g
    return objective,gradient


def solve(R,initial,mode,objective,gradient):
    x=np.zeros(11)
    y=x.copy()
    F=objective(x)
    lower=-np.inf
    calls,M=1,initial
    width,count,q=1,0,0.
    probes,changes,when=0,0,None
    N_U=None
    for k in range(LIMIT+1):
        g=gradient(x)
        j=int(np.argmax(np.abs(g[:-1])))
        s=np.zeros(11)
        if abs(g[j])>.25:
            s[j]=-R*np.sign(g[j])
            s[-1]=R
        d=s-x
        G=-(g[:-1]@d[:-1]+.25*d[-1])
        lb=F-G
        lower=max(lower,lb)
        assert G>=-1e-12 and lower<=F+1e-12
        if F-lower<=TOL and N_U is None:
            N_U=k
        if G<=TOL:
            assert N_U is not None
            assert calls<=1+2*k+ceil(log2(max(1,10/initial)))+probes
            return N_U,k,calls,probes,changes,when,float(G),float(F-lower)
        if k==LIMIT:
            raise RuntimeError("Iteration limit reached")
        d2=d[:-1]@d[:-1]+d[-1]*d[-1]
        M/=2
        while True:
            a=min(1.,G/(M*d2))
            candidate=s if a==1 else x+a*d
            Fc=objective(candidate)
            calls+=1
            if Fc<=F-a*G+.5*M*a*a*d2:break
            M*=2
            assert M<1e5
        if mode!="off":
            q=(1-a)*q+a
            y=(1-a/q)*y+(a/q)*s
            count+=1
            if count==width:
                # Convexity at x gives F(y)>=F+g.(y-x).
                # Skip identical candidates and use strict comparison for ties.
                if (mode=="full" or (mode=="first" and k==0) or (mode=="late" and k>0)
                        or (mode=="screen" and q<1 and F+g@(y-x)<Fc)):
                    probes+=1
                    Fy=objective(y)
                    calls+=1
                    if Fy<=Fc:
                        if np.linalg.norm(y-candidate)>1e-12:
                            changes+=1
                            if when is None:when=k+1
                        candidate,Fc=y.copy(),Fy
                count,width,q=0,2*width,0.
        assert Fc<=F-a*G/2+1e-13
        x,F=candidate,Fc
        assert np.linalg.norm(x[:-1],ord=1)<=x[-1]+1e-11 and x[-1]<=R+1e-11


def summary(data):
    for init in sorted(set(r[0] for r in data)):
        group=[r for r in data if r[0]==init]
        base=[r for r in group if r[2]=="off"]
        assert len(base)==100
        for mode in MODES:
            test=[r for r in group if r[2]==mode]
            assert [r[1] for r in test]==[r[1] for r in base]
            ks=[r[4] for r in test]
            cmp=[a[4]-b[4] for a,b in zip(test,base)]
            fc=[r[5] for r in test]
            print(init,mode,"min median max",min(ks),median(ks),max(ks),
                  "better equal worse",sum(t<0 for t in cmp),cmp.count(0),sum(t>0 for t in cmp),
                  "sum k",sum(ks),"median calls",median(fc),"sum calls",sum(fc),
                  "worst extra steps",max(cmp),"at R",test[cmp.index(max(cmp))][1])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"data")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    evaluate,grad=model()
    data=[]
    for init in (1.,1.26):
        for i in range(1,101):
            for mode in MODES:
                R=i/100
                values=solve(R,init,mode,evaluate,grad)
                data.append((init,R,mode,*values))
    with (args.out/"diabetes_grid.csv").open("w",encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow("init R block N_U N_G f_calls checks changes first_change gap_end U_end".split())
        writer.writerows(data)
    summary(data)
