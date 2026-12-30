"""Certified transition counts from R_0 up to R_J, without a step-by-step run.

Python 3.8+ standard library only.  All noninteger calculations use closed
decimal intervals with directed rounding.  No logarithm or fractional power
is used in deciding the two strict inequalities at a switching index.
"""
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING
from math import isqrt

DIGITS = 82
down = Context(prec=DIGITS, rounding=ROUND_FLOOR)
up = Context(prec=DIGITS, rounding=ROUND_CEILING)
SCALE = 10**DIGITS


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def box(x):
    if isinstance(x, I):
        return x
    if isinstance(x, int):
        return I(Decimal(x), Decimal(x))
    raise TypeError("Only integer constants may be implicit.")


class I:
    """Closed interval.  All divisions below have positive denominators."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        check(isinstance(lo, Decimal) and isinstance(hi, Decimal)
              and lo.is_finite() and hi.is_finite() and lo <= hi, "endpoints")
        self.lo, self.hi = lo, hi

    def __neg__(self):
        # Unary minus would use the default precision.
        return I(self.hi.copy_negate(), self.lo.copy_negate())

    def __add__(self, b):
        b = box(b)
        return I(down.add(self.lo, b.lo), up.add(self.hi, b.hi))

    __radd__ = __add__

    def __sub__(self, b):
        return self + (-box(b))

    def __rsub__(self, b):
        return box(b) + (-self)

    def __mul__(self, b):
        b = box(b)
        if self.lo >= 0 and b.lo >= 0:
            return I(down.multiply(self.lo, b.lo), up.multiply(self.hi, b.hi))
        pairs = ((self.lo, b.lo), (self.hi, b.lo),
                 (self.lo, b.hi), (self.hi, b.hi))
        return I(min(down.multiply(x, y) for x, y in pairs),
                 max(up.multiply(x, y) for x, y in pairs))

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = box(b)
        check(b.lo > 0, "positive divisor")
        if self.lo >= 0:
            return I(down.divide(self.lo, b.hi), up.divide(self.hi, b.lo))
        return self * I(down.divide(Decimal(1), b.hi),
                        up.divide(Decimal(1), b.lo))

    def __rtruediv__(self, b):
        return box(b) / self

    def root(self):
        check(self.lo > 0, "square root")

        def integer_part(d):
            n, q = d.as_integer_ratio()
            return isqrt(n * SCALE**2 // q)

        return I(down.divide(Decimal(integer_part(self.lo)), Decimal(SCALE)),
                 up.divide(Decimal(integer_part(self.hi) + 1), Decimal(SCALE)))


def log2floor(v):
    """Integer floor of log2 for a positive decimal endpoint."""
    n, q = v.as_integer_ratio()
    check(n > 0 and q > 0, "positive logarithm")
    e = n.bit_length() - q.bit_length()
    if (n << max(-e, 0)) < (q << max(e, 0)):
        e -= 1
    return e


def count(T0, k, A, D, L1, C):
    """Return n = number of steps to Z in one series and two diagnostics."""
    check(min(T0.lo, k.lo, A.lo, D.lo, L1.lo, C.lo) > 0, "coefficients")
    x1 = 1 - D * (1 + k/2) / (A*T0)
    theta = k*D*D/A
    r = (1-theta)/(1+theta)
    c = 1/(1+theta)
    check(x1.lo > 0 and x1.hi < 1 and (r-c*x1).lo > 0 and r.hi < 1,
          "domain of iteration")
    # (1+k*A*zeta^2)*(L1*T+u-C) = a*zeta^2 + b*zeta - C.
    a = A + k*(D*L1-C*A)
    b = L1-D
    check(a.lo > 0, "unique positive root")
    zstar = ((b*b + 4*a*C).root() - b)/(2*a)
    xstar = 1 - D/(A*zstar)
    check(0 < xstar.lo <= xstar.hi < x1.lo, "threshold in range")

    lam = c/r

    def P(x):
        w = lam*x
        return x*(1-w+w*w/2)

    w1 = lam*x1
    h1 = w1*(1-r)/(1-c*x1)
    err = r*x1*h1*(h1+w1*w1)/(2*(1-r))
    threshold, v = P(xstar), P(x1)
    check((v-err).lo > threshold.hi and threshold.lo > 0, "initial sign")
    # Find the largest e with P(x1)*r^e - err > P(xstar) by binary lifting.
    powers = [r]
    while (v*powers[-1]).hi >= threshold.lo:
        powers.append(powers[-1]*powers[-1])
        check(len(powers) < 100, "upper bound on number of bits")
    exponent = 0
    for bit in reversed(range(len(powers))):
        candidate = v*powers[bit]
        if (candidate-err).lo > threshold.hi:
            exponent += 1 << bit
            v = candidate
        else:
            check(candidate.hi < threshold.lo, "ambiguous threshold")
    # The two strict signs certify e=n-2 and hence the exact switching index.
    margin = min((v-err-threshold).lo, (threshold-v*r).lo)
    check(margin > 0 and err.lo > 0, "switching signs")
    return exponent+2, log2floor(err.hi)+1, log2floor(margin)


def cycles(B):
    k = box(1)/(10000*B*B)
    eta = box(2).root()/(2*B*B)
    c0 = box(21)/10 + eta
    W = box(1)
    for j in range(B//2000):
        E = box(B-100*j)/B
        T0 = B + E - box(1)/10
        A = box(4)/B + W*W/(B*B*T0*T0)
        D = 4-E/T0
        L1 = 4-4*c0/B-W/(5*B*B*T0)
        C = 4*B-4*c0+2+eta
        yield count(T0, k, A, D, L1, C)
        W = W-box(10)/(3*B-100*j+50)


def hill(N):
    k = box(1)/10**18
    eta = box(2).root()/(2*N*N)
    delta = box(1000)/(N*N)
    t0 = 1 + box(3)/N
    W = box(1)
    for j in range(N*N//20000):
        y = 1-j*delta
        E = y+t0
        A = (N+t0)*(N+t0)+1+W*W/N**4
        D = N*(N+t0)+N-y
        L1 = (N+1)*(N+t0)-5-W/(5*N**4)
        C = N*N+2*N-1-eta
        yield count(box(1), k, A, D, L1, C)
        W = W-delta/(10*(4+E+delta/2))


def report(name, rows):
    rows = list(rows)
    total = sum(n+2 for n, _, _ in rows)
    max_error = max(e for _, e, _ in rows)
    min_margin = min(m for _, _, m in rows)
    print(f"{name:15} {len(rows):5} {total:20,} {max_error:7} {min_margin:7}")


if __name__ == "__main__":
    print("family              J  steps R_0 to R_J    err<2^  gap>=2^")
    for i in range(7):
        B = 10000 * 2**i
        report(f"cycles B={B}", cycles(B))
    report("hill N=10000", hill(10000))
