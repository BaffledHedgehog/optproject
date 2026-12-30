"""Section 1.1. Exact number of FW steps from inequalities over fractions.

No numerical optimization or repeated floating-point updates. Run with
Python 3.10+ and no packages. The floating-point output is illustrative.
"""
from fractions import Fraction as Q
from math import factorial, isqrt

if not __debug__:
    raise RuntimeError("Run without -O: assertions are part of the proof.")

def ceiling(x):
    return -(-x.numerator // x.denominator)

def sqrt_bounds(x, decimals=50):
    m=10**decimals
    k=isqrt(x.numerator*m*m//x.denominator)
    u=Q(k,m)
    v=Q(k+1,m)
    assert u*u<=x<v*v
    return u,v

r=Q(1,10**5)
b=r**4
eps=b/2
P=(Q(-1,8),Q(1,8))
s=(r,b)
L1=Q(516,1000)
# Rational bounds for e and the gradient norm at P.
e0=sum((Q(1,factorial(i)) for i in range(25)),Q(0))
e1=e0+Q(26,25*factorial(25))
g0,g1=sqrt_bounds(Q(1025,1024))
G=Q(33,256)+r/32-b
distance=(r-P[0])**2+(b-P[1])**2
star=G/distance
assert b-r/32<0 and b<1 and r<1
assert G>eps and b>eps
assert Q(41246,10000)<star<Q(41247,10000)
print('threshold',float(star),'epsilon',float(eps))
for L0 in (Q(1),Q(401,400)):
    start_min=e0*(L0+L1*g0)
    start_max=e1*(L0+L1*g1)
    M_min=e0*(L0+L1)
    M_max=e1*(L0+L1)
    print('L0',float(L0),'M0',float(start_min))
    if L0==1:
        assert Q(41215,10000)<start_min<=start_max<Q(41217,10000)<star
        assert M_min*(r*r+b*b)>b
        # The first full step reaches s. If X=l*s with l>0, the
        # subsequent update is l <- max(0,l-b/(M ||s||^2)).
        a=(r*r+b*b)/(2*b)
        assert Q('20604576259.71')<M_min*a<=M_max*a<Q('20604576259.73')
        n=ceiling(M_min*a)
        assert n==ceiling(M_max*a)
        assert (n-1)*b/(M_min*(r*r+b*b))<Q(1,2)
        assert n*b/(M_max*(r*r+b*b))>=Q(1,2)
        assert 1+n==20604576261
        print('transitions to first gap <= epsilon',1+n)
    else:
        assert star<Q(41283,10000)<start_min<=start_max<Q(41284,10000)
        lo=star/start_max
        hi=star/start_min
        assert Q(999,1000)<lo<=hi<Q(9992,10000)
        xmin=P[0]+lo*(r-P[0])
        xmax=P[0]+hi*(r-P[0])
        ymin=P[1]+hi*(b-P[1])
        ymax=P[1]+lo*(b-P[1])
        assert -Q(1,16)<xmin<=xmax<0 and eps<ymin
        assert xmin>-Q(1,1000) and Q(1,10000)<ymin<ymax<Q(1,1000)
        assert M_max*(xmin*xmin+ymax*ymax)<Q(1,10**5)<ymin
        print('X1 in',tuple(map(float,(xmin,xmax,ymin,ymax))))
        print('transitions to exact optimum',2)
print('All inequalities checked over rational numbers.')
