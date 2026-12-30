"""Directed integer-interval checks for Section 3.3, Python >= 3.10.

Produces results/relu_certificate.txt with the first-hit indices, an
enclosure for chi_240 and enclosures for the two limiting curvatures.
No floating-point operations are used. The tail proof is in the paper.
"""
from pathlib import Path
from math import isqrt, factorial
from fractions import Fraction


P = 380
B = 10**P


def bound(x):
    if isinstance(x, I):
        return x
    if isinstance(x, int):
        return I(x*B, x*B)
    if isinstance(x, str):
        f = Fraction(x)
        n, d = f.numerator*B, f.denominator
        return I(n//d, -(-n//d))
    raise TypeError(x)


class I:
    def __init__(self,l,u):
        assert isinstance(l,int) and isinstance(u,int) and l <= u
        self.l, self.u = l,u

    def __neg__(self):
        return I(-self.u, -self.l)

    def __abs__(self):
        return self if self.l >= 0 else (-self if self.u <= 0 else I(0, max(-self.l,self.u)))

    def __add__(self, other):
        y = bound(other)
        return I(self.l+y.l,self.u+y.u)
    __radd__=__add__

    def __sub__(self,other):
        return self+(-bound(other))
    def __rsub__(self,other):
        return bound(other)+(-self)

    def __mul__(self,other):
        y = bound(other)
        t = [i*j for i in [self.l,self.u] for j in [y.l,y.u]]
        return I(min(t)//B, -(-max(t)//B))
    __rmul__=__mul__

    def __truediv__(self,other):
        y = bound(other)
        assert y.l>0
        return I(min(i*B//j for i in [self.l,self.u] for j in [y.l,y.u]),
                 max(-(-i*B//j) for i in [self.l,self.u] for j in [y.l,y.u]))
    def __rtruediv__(self,other):
        return bound(other)/self

    def __lt__(self,other):
        return self.u < bound(other).l
    def __gt__(self,other):
        return self.l > bound(other).u

    def root(self):
        assert self.l>=0
        return I(isqrt(self.l*B),isqrt(self.u*B)+1)

    def show(self,n=14):
        assert self.l>=0
        def fmt(i):
            return f"{i//(10**n)}.{i%(10**n):0{n}}"
        u=10**(P-n)
        return "["+fmt(self.l//u)+", "+fmt(-(-self.u//u))+"]"


def atan(x):
    # Alternating series at a nonnegative argument below 0.7.
    assert x.l>=0 and x<bound("0.7")
    term=x
    acc=x
    x2=x*x
    for j in range(1,1800):
        term=term*x2
        part=term/(2*j+1)
        if part.u<=2:
            return acc+I(-part.u,part.u)
        acc=acc-part if j%2 else acc+part
    raise ArithmeticError("Series too long")


PI = 16*atan(bound(1)/5)-4*atan(bound(1)/239)
E = sum(bound(1)/factorial(j) for j in range(211)) + I(0,1)
assert 210*factorial(210) > B
A = bound("1.8")/bound(2).root()
M0 = E*bound("1.01")
TAU = 1-1/(2*M0)


def replay(start):
    x,y = (bound(0),A) if start=="up" else (-A,A)
    hits={}
    for k in range(241):
        w=x+2
        assert w>0 and y>0
        d2=w*w+y*y
        theta=2*atan(y/(d2.root()+w))
        gx=x/2+(theta-y*w/d2)/PI
        gy=y/2-(y*y/d2)/PI
        assert (gx>0 or gx<0) and gy>0
        S=abs(gx)+abs(gy)
        r=abs(abs(gx)-abs(gy))/S
        dx=(-A if gx>0 else A)-x
        dy=-A-y
        gap=-gx*dx-gy*dy
        assert gap>0
        for j in (4,6,8):
            if j not in hits:
                level=bound(7)/10**(j+1)
                if gap<level:
                    hits[j]=k
                else:
                    assert gap>level
        if k<240:
            step=gap/((M0+E*(gx*gx+gy*gy).root())*(dx*dx+dy*dy))
            assert 0<step<1
            x+=step*dx
            y+=step*dy
    return hits,S,r


def curvature(r):
    return 1/(bound("3.6")*(1+r*r).root())


def run():
    assert bound("0.817")<TAU<bound("0.818")
    h,s,r=replay("up")
    d,_,_=replay("diag")
    assert h=={4:96,6:141,8:187} and d=={4:57,6:80,8:103}
    assert s<bound("0.000000000025")
    assert bound("0.9646379765")<r<bound("0.9646379767")
    # At even k>=240 the total drift in r is bounded by 36 S_240/(1-.84).
    err=225*s
    even=r+I(-err.u,err.u)
    assert even>TAU
    odd=TAU/even
    assert odd<TAU+bound("0.04") and odd<even
    assert bound("0.199921555")<curvature(even)<bound("0.199921557")
    assert bound("0.211873009")<curvature(odd)<bound("0.211873011")
    return "\n".join([
        "Scale: 10^-"+str(P), "up first hits: "+str(h), "diagonal first hits: "+str(d),
        "tau = "+TAU.show(), "S_240 = "+s.show(18), "chi_240 = "+r.show(14),
        "even chi limit in "+even.show(), "odd chi limit in "+odd.show(),
        "even lambda limit in "+curvature(even).show(),
        "odd lambda limit in "+curvature(odd).show(),
        "All interval checks passed."
    ])+"\n"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    out=Path(__file__).resolve().parents[1]/'results'
    out.mkdir(exist_ok=True,parents=True)
    report=run()
    print(report,end="")
    (out/'relu_certificate.txt').write_text(report,encoding="utf-8")
