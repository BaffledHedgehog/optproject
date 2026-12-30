"""Variable curvature on the same Appendix D grid as diabetes_grid.py.

All 200 settings of the original and the model-tested block rule are read
from diabetes_grid.csv. Compare with the gap-halving and trial variants.
Use OPENBLAS_NUM_THREADS=1 for the recorded floating-point run.
"""
import argparse, csv
from math import ceil,log2
from statistics import median
import numpy as np
from blocks import OUT, write_csv
from diabetes_grid import model, TOL

WIDTHS=(1,8,32)
HEADER="init R rule m_init queries f_calls trials failures changes gap".split()


def solve(R,initial,method,width,objective,gradient,tol=TOL):
    # All ordinary steps share a single sequence of accepted curvature estimates.
    calls=trials=values=changes=failures=steps=rejects=0
    M=initial
    def measure(x):
        nonlocal values
        values+=1
        return float(objective(x))
    def query(x,F,temp=False):
        nonlocal calls,trials
        calls+=1
        trials+=int(temp)
        assert calls<=300001
        g=gradient(x)
        j=int(np.argmax(np.abs(g[:-1])))
        s=np.zeros(11)
        if abs(g[j])>.25:
            s[j]=-R*np.sign(g[j])
            s[-1]=R
        d=s-x
        G=float(-(g[:-1]@d[:-1]+.25*d[-1]))
        assert G>=-1e-12 and np.linalg.norm(x[:-1],1)<=x[-1]+1e-10 and x[-1]<=R+1e-10
        return x,F,s,max(G,0.)
    def advance(record,temp=False):
        nonlocal M,steps,rejects
        x,F,s,G=record
        d=s-x
        norm2=d[:-1]@d[:-1]+d[-1]*d[-1]
        M/=2
        steps+=1
        while True:
            alpha=min(1.,G/(M*norm2))
            raw=s.copy() if alpha==1. else x+alpha*d
            new=measure(raw)
            if new<=F-alpha*G+.5*M*alpha**2*norm2:
                break
            M*=2
            rejects+=1
            assert M<1e6
        return query(raw,new,temp),alpha

    initial_x=np.zeros(11)
    u=query(initial_x,measure(initial_x))
    while u[3]>tol:
        threshold=u[3]/2
        q,full=0.,False
        for i in range(1,width+1):
            b,alpha=advance(u)
            full=full or alpha==1.
            if not full:
                q=(1-alpha)*q+alpha
                y=u[2].copy() if i==1 else (1-alpha/q)*y+(alpha/q)*u[2]
            if method=="FW" or b[3]<=threshold or i<width or (method=="HALVE" and b[3]<=tol):
                u=b
                if u[3]<=tol or u[3]<=threshold:
                    break
                continue
            failures+=1
            if not full:
                v=query(y,measure(y),method=="PROBE")
                if method=="PROBE":
                    base,count=v[3],0
                    while v[3]>b[3] and count<width:
                        v,_=advance(v,True)
                        count+=1
                        if v[3]<=base/2:
                            count,base=0,v[3]
                    if v[3]==0 or (v[3]<=b[3] and v[1]<=b[1]):
                        changes+=1
                        b=v
                    assert b[1]<=u[1]+1e-12
                else:
                    b=v
                    changes+=1
            u=b
            width*=2
    assert rejects<=steps+ceil(log2(max(1,10/initial)))
    assert values==calls+rejects and values<=2*calls+ceil(log2(max(1,10/initial)))
    return (calls,values,trials,failures,changes,f"{u[3]:.11g}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=type(OUT),default=OUT)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    ref={}
    with (OUT/"diabetes_grid.csv").open(encoding="utf-8") as f:
        for t in csv.DictReader(f):
            if t["block"] in ("off","full"):
                ref[float(t["init"]),float(t["R"]),t["block"]]=int(t["N_G"])+1,int(t["f_calls"])
    assert len(ref)==400
    obj,grad=model()
    data=[]
    for init in (1.,1.26):
        for j in range(1,101):
            radius=j/100
            for method,width in [('FW',1)]+[(s,m) for s in ("HALVE","PROBE") for m in WIDTHS]:
                row=solve(radius,init,method,width,obj,grad)
                if method=="FW":
                    assert row[:2]==ref[init,radius,"off"],(init,radius,row,ref[init,radius,"off"])
                data.append((init,radius,method,width,*row))
    write_csv(args.out/"halving_diabetes.csv",HEADER,data)
    print("Both initializations together; number of settings = 200.")
    print("method width median max total_queries total_f  fewer/equal/more queries vs FW then BLOCK")
    for method,width in [('FW',1),('BLOCK',1)]+[(s,m) for s in ("HALVE","PROBE") for m in WIDTHS]:
        rows=[t for t in data if t[2]==method and t[3]==width]
        costs={(t[0],t[1]):t[4:6] for t in rows}
        if method=="BLOCK":
            costs={(i,r):v for (i,r,name),v in ref.items() if name=="full"}
        assert len(costs)==200
        qs,fs=zip(*costs.values())
        stats=[]
        for base in ("off","full"):
            d=[v[0]-ref[i,r,base][0] for (i,r),v in costs.items()]
            stats.append("/".join(map(str,(sum(x<0 for x in d),d.count(0),sum(x>0 for x in d)))))
        print(method,width,median(qs),max(qs),sum(qs),sum(fs),*stats)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
