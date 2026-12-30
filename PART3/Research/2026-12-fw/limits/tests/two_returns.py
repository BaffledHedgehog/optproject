"""Rational interval proof for two simultaneous returns on Delta_4.

Run in Python 3. No floating-point numbers enter the inequalities.
The displayed centres, radius and matrix B suffice to repeat the proof
without using an optimizer or a system for finding zeros.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR

class Box:
    __slots__ = ("lo", "hi")
    def __init__(self, lo, hi=None):
        self.lo = Q(lo)
        self.hi = Q(hi) if hi is not None else self.lo
        if self.lo > self.hi:
            raise ValueError("empty interval")

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __add__(self, other):
        y = box(other)
        return Box(self.lo + y.lo, self.hi + y.hi)
    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        y = box(other)
        p = self.lo * y.lo, self.lo * y.hi, self.hi * y.lo, self.hi * y.hi
        return Box(min(p), max(p))
    __rmul__ = __mul__

    def __truediv__(self, y):
        y = box(y)
        if y.lo <= 0 <= y.hi:
            raise ZeroDivisionError("interval contains 0")
        return self * Box(1/y.hi, 1/y.lo)

    def upper(self):
        return max(abs(self.lo), abs(self.hi))

    def lower(self):
        return max(self.lo, -self.hi, Q(0))

    def __repr__(self):
        return "[" + decimal(self.lo, False) + ", " + decimal(self.hi, True) + "]"


def box(x):
    return x if isinstance(x, Box) else Box(x)


def decimal(x, up=True):
    # Decimal is only used for rounding the final output outwards.
    with localcontext() as c:
        c.prec = 14
        c.rounding = ROUND_CEILING if up else ROUND_FLOOR
        return str(Decimal(x.numerator)/Decimal(x.denominator))


WORDS = ("012101001", "102100110")
PI = Q(14,500), Q(15,500), Q(471,500)
V = tuple((int(i==0)-PI[0], int(i==1)-PI[1]) for i in range(3))
LEN2 = tuple(x*x + y*y + (x+y)**2 for x, y in V)
CENTER = tuple(map(Q, (
    "0.575989043770546414679822", "0.276285167326346303743352",
    "0.571349100376427222642927", "0.274352231692683970653846")))
RADIUS = Q(1,10**16)
B = [[Q(v) for v in row.split()] for row in (
    "-77.54002945 -51.89740303 83.64695938 46.13380204",
    "67.05266179 64.44521110 -72.67564133 -58.91027091",
    "-91.49555728 -65.95383296 97.92656111 59.86401881",
    "90.75503894 43.65422961 -96.20178205 -37.66515532")]


def det(matrix):
    n = len(matrix)
    total = 0
    for p in permutations(range(n)):
        term = (-1)**sum(p[j]>p[k] for j,k in combinations(range(n),2))
        for j in range(n):
            term *= matrix[j][p[j]]
        total += term
    return total


def dot(x, y):
    return sum(u*v for u,v in zip(x,y))


def mul(x, y):
    return [[dot(row,col) for col in zip(*y)] for row in x]


def returns(params, certify=False):
    a,b,c,r = params
    zero = Box(0)
    # Derivative matrices are stored as four columns, each a 2-vector.
    residual, jac, response, states = [], [], [], [(-r, -r)]
    ms, sums, gs, steps = [], [], [], []
    for word in WORDS:
        y = (-r, -r)
        dy = [(zero, zero)]*3 + [(Box(-1), Box(-1))]
        dchi = [(zero, zero)]*4
        total = 0
        gaps = []
        D = []
        for j, char in enumerate(word):
            i = int(char)
            v = V[i]
            x0,x1 = v
            h = a*x0+b*x1, b*x0+c*x1       # K v
            dh = [(x0,0), (x1,x0), (0,x1), (0,0)]
            scores = [dot(y,vv) for vv in V]
            if j:
                ms.extend((scores[l]-scores[i]).lo for l in range(3) if l!=i)
                states.append(y)
            else:
                # The two smallest scores coincide identically by y_0=(-r,-r).
                assert r.lo > 0 and i in (0,1)
            g = 1-scores[i]
            d = g/LEN2[i]
            gaps.append(g)
            total += d
            D.append(d)

            def linear(u):
                return tuple(u[k]-h[k]*dot(u,v)/LEN2[i] for k in range(2))

            dy = [tuple(x+d*e for x,e in zip(linear(u),dh[l]))
                  for l,u in enumerate(dy)]
            x,z = y[0]+r,y[1]+r
            # chi = x^2, z^2, x^3, z^3 in translated y-coordinates.
            gradients = [(2*x,0),(0,2*z),(3*x*x,0),(0,3*z*z)]
            dchi = [tuple(value-hh*dot(h,grad)/LEN2[i]
                          for value,hh in zip(linear(u),h))
                    for u,grad in zip(dchi,gradients)]
            y = tuple(value+d*hh for value,hh in zip(y,h))

        residual.extend([value+r for value in y])
        jac.extend([x+int(l==3) for l,x in enumerate(row)] for row in zip(*dy))
        response.extend([*row] for row in zip(*dchi))
        sums.append(total)
        gs.append(gaps)
        steps.append(D)

    if certify:
        assert sum(PI)==1 and min(PI)>0
        for sign,level in [(1,Q(28,100)),(-1,Q(30,100))]:
            x = sign*(a-2*level)
            y = sign*(b-level)
            z = sign*(c-2*level)
            assert x.lo>0 and (x*z-y*y).lo>0
        print("Generalized eigenvalues of (K,J) in (0.28, 0.30)")
        assert min(ms)>Q("0.0035")
        print("Smallest strict margin >", decimal(min(ms),False))
        sep=min(max((x-y).lower() for x,y in zip(u,v)) for u,v in combinations(states,2))
        assert len(states)==17 and sep>Q("0.021")
        print("Minimum separation in infinity norm >",decimal(sep,False))
        response_det=det(response)
        assert Q("-0.099")<response_det.lo<=response_det.hi<Q("-0.098")
        print("Determinant of the four polynomial responses",response_det)
        for word,S,g,D in zip(WORDS,sums,gs,steps):
            assert [word.count(str(i)) for i in range(3)]==[4,4,1]
            assert min(d.lo for d in D)>0
            assert g[2].hi<Q("1.015")<Q("1.10")<min(t.lo for j,t in enumerate(g) if j!=2)
            assert g[2].lo>Q("1.013")
            print(word,"sum D",S,"9/sum D",Box(9)/S,"smallest G/z",g[2])
        A,Bs=sums
        assert Q("213.23741561719")<A.lo<A.hi<Q("213.23741561720")
        assert Q("213.24571331280")<Bs.lo<Bs.hi<Q("213.24571331281")
        assert A.hi<Bs.lo and gs[0][2].hi<gs[1][2].lo
        c=PI[2]*LEN2[2]
        assert c==Q("0.004755216")
        delta=Bs/A-1
        assert (c*A-1).lo>Q("0.013") and (c*Bs).hi<Q("1.015")
        assert 0<delta.lo and delta.hi<Q("0.00004")
        lower=9*c*A/Bs
        upper_g=9*c*(2-A/Bs)
        upper_u=9*c*(1+delta*(c*A-1)/(c*Bs-1))
        print("Single-word stopping coefficient",decimal(9*c))
        print("Alternating runs, common liminf",lower)
        print("limsup by G",upper_g,"limsup by U",upper_u)
        diff=upper_g-upper_u
        assert Q("4.61e-9")<diff.lo<diff.hi<Q("4.63e-9")
        print("Difference of limsups",diff)
    return residual,jac


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that inequalities are checked")
    assert det(B)!=0
    f,_=returns(tuple(Box(x) for x in CENTER))
    _,j=returns(tuple(Box(x-RADIUS,x+RADIUS) for x in CENTER),True)
    residual=max(dot(row,f).upper() for row in B)
    lip=max(sum((int(l==m)-v).upper() for m,v in enumerate(row))
            for l,row in enumerate(mul(B,j)))
    print("Norm B F(center) <=",decimal(residual))
    print("Supremum of norm I-B F' <=",decimal(lip))
    assert residual<Q("4e-25") and lip<Q("4e-8")
    assert residual+RADIUS*lip<RADIUS
    print("OK. Unique common root inside the stated box.")


if __name__=="__main__":
    main()
