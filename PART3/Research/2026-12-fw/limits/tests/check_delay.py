"""Numerical cross-check of the delayed full step with all vertices.

This is not the proof. In particular, adding an exponentially small term
to G will round it away. Compare vertex scores directly and use mpmath's
arbitrary exponents to avoid representing exp(-1/u) by a spurious zero.
"""
import mpmath as mp


def run(m, tail=100, endpoint=False):
    a=mp.mpf(1)/16
    delta=mp.mpf(12)*mp.exp(-12)/10
    lengths=[mp.mpf(64)**(m-1-i) for i in range(m)]

    def vertex(x,y,t,k=-1,base=False):
        u=[mp.mpf(0)]*m
        if k>=0:
            u[k]=lengths[k]
            if k>0:
                u[k-1]=-lengths[k]
        if base and m:
            u[-1]=-a/4
        return [mp.mpf(x),mp.mpf(y),mp.mpf(t)]+u

    top=vertex(0,0,a)
    base=vertex(delta,a,0,base=True)
    ends=[vertex(x,0,0) for x in (-1,1)]
    chain=[vertex(0,0,0,i) for i in range(m)]
    vertices=chain+[base]+ends+[top]
    current=top
    full=[]
    for k in range(m+tail):
        x,y,t=current[:3]
        u=current[3:]
        ey=mp.mpf(3)/4*mp.exp(-mp.mpf(3)/(4*y))/(y*y) if y>0 else mp.mpf(0)
        g=[x,ey,mp.mpf(1)]+[mp.exp(-1/w) if w>0 else mp.mpf(0) for w in u]
        costs=[mp.fdot(g,b) for b in vertices]
        i=costs.index(min(costs))
        if k==0 and endpoint:
            i=vertices.index(ends[1])
            assert costs[i]==min(costs)
        if k:
            assert costs.count(costs[i])==1
        if k<=m and not endpoint:
            assert i==k
        else:
            assert vertices[i] in ends
        d=[b-w for b,w in zip(vertices[i],current)]
        M=mp.e*(1+mp.norm(g))
        G=-mp.fdot(g,d)
        assert G>0
        alpha=min(mp.mpf(1),G/(M*mp.fdot(d,d)))
        if alpha==1:
            full.append(k)
        if 0<k<=m:
            assert mp.norm(u)<=a/(2*lengths[k-1]) and u[k-1]>0
            assert all(w<=0 for i,w in enumerate(u) if i!=k-1)
            assert 31*a/32<=t<=a
        if k>m:
            if endpoint:
                assert y==0 and 0<abs(x)<=t/5
            else:
                assert 0<abs(x)<=g[1]*y/5 and t==0
                assert not m or u[-1]==-y/4
        current=[b+alpha*w for b,w in zip(current,d)] if alpha<1 else vertices[i]
    assert full==([] if endpoint else [m])
    print("m =",m,"first =",("V+" if endpoint else ("C1" if m else "B")),
          "steps =",m+tail,"full =",full,"unique after k=0")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that inequalities are checked.")
    for precision in (70,110):
        print("Working precision:",precision,"decimal digits")
        with mp.workdps(precision):
            run(0,endpoint=True)
            for m in (0,1,2,3,4,8,16,24):
                run(m)
