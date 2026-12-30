"""Interval certificate of the first three block steps with many small weights.

Python 3, no dependencies outside this folder. Endpoints are fractions.
The parameter t is the reciprocal of the number of inactive coordinates.
"""
from math import isqrt, factorial
from fractions import Fraction as Q
from two_returns import Box

def round_out(x, scale=10**14):
    return Box(Q((x.lo*scale).__floor__(),scale),Q((x.hi*scale).__ceil__(),scale))


def root(x, scale=10**14):
    def floor(v):
        return isqrt((v.numerator*scale**2)//v.denominator)
    assert x.lo>0
    return Box(Q(floor(x.lo),scale),Q(floor(x.hi)+1,scale))

# Sum through 16! and bound the remaining positive terms by a geometric series.
a=sum(Q(1,factorial(i)) for i in range(17))
E=Box(a,a+Q(2,factorial(17)))


def trial(z,t):
    # Two equal large weights and a total z on m equally weighted coordinates.
    x=y=(1-z)/2
    for j in (0,1,2):
        i=j%2
        if not i and j: assert x.hi<y.lo
        if i: assert y.hi<x.lo
        assert min(x.lo,y.lo,z.lo)>0
        dx,dy=1-i-x,i-y
        g=(1-x)*dx+(1-y)*dy+t*z*z
        norm=dx*dx+dy*dy+t*z*z
        M=E*(1+root((1-x)*(1-x)+(1-y)*(1-y)+t*z*z))
        alpha=round_out(g/(M*norm))
        assert 0<alpha.lo<alpha.hi<1
        if j==0:
            # At the first check the candidate equals e_1.
            assert (g-M*norm/2).hi<0
        if j==1:
            prev=alpha
        if j==2:
            # y_3 is a convex combination of e_2 and e_1.
            u=round_out(alpha/((1-alpha)*prev+alpha))
            dv=1-u-y
            norm=(u-x)*(u-x)+dv*dv+t*z*z
            diff=(1-x)*(u-x)+(1-y)*dv+t*z*z-M*norm/2-alpha*g/2
            return u,norm,diff
        x,y,z=x+alpha*dx,y+alpha*dy,(1-alpha)*z


def grid(z0,z1,nz,nt):
    us=[]; ns=[]; gains=[]
    for j in range(nz):
        z=Box(z0+j*(z1-z0)/nz,z0+(j+1)*(z1-z0)/nz)
        for k in range(nt):
            t=Box(Q(k,100*nt),Q(k+1,100*nt))
            a,b,c=trial(z,t)
            us.append(a); ns.append(b); gains.append(c)
    def hull(L):return Box(min(s.lo for s in L),max(s.hi for s in L))
    print("z",z0,z1,"boxes",nz,nt,"u",hull(us),"length^2",hull(ns),"gain",hull(gains))
    return hull(us),hull(ns),hull(gains)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    fixed=Q(1,4)
    left,right=Q(9,20),Q(49,100)
    u,d,g=grid(fixed,fixed,1,10)
    assert Q("0.47")<u.lo<=u.hi<Q("0.49") and d.hi<1 and g.lo>0
    u0,d0,g0=grid(left,left,1,40)
    u1,d1,g1=grid(right,right,1,40)
    assert u0.hi<Q(1,2)<u1.lo
    u,d,g=grid(left,right,160,10)
    assert d.hi<1 and g.lo>0
    print("All checks passed.")
