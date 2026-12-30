"""Exact finite consistency tests for §§2.5–2.7. Run with ordinary Python 3."""
from fractions import Fraction as F
from itertools import product


def distance(x):
    return min(x % 1, (-x) % 1)


def mean(values):
    values = list(values)
    return sum(values, F(0)) / len(values)


def periodic_sum(values, rho):
    return sum(rho**i * v for i, v in enumerate(values)) / (1 - rho**len(values))


def brackets(q, rho):
    # For A=t, B=1-t, the discontinuity of y is t.
    # The periodic solution is y_i=K_i-rho*t/delta.
    delta = 1 - rho
    k = periodic_sum([1 - i for i in q[::-1]], rho)
    lo, hi = F(0), F(1)
    for i in q:
        if i:
            hi = min(hi, delta * k)
        else:
            lo = max(lo, delta * k)
        k = rho * k + 1 - i
    return lo, hi


def evaluate(q, rho, t):
    delta = 1 - rho
    A, B = t, 1 - t
    S = 1 / A + 1 / B
    a = [1 / A - S * bit for bit in q]
    u0 = delta * periodic_sum(a[::-1], rho)
    u = [u0]
    for v in a:
        assert v * u[-1] <= 0
        u.append(rho * u[-1] + delta * v)
    assert u.pop() == u0
    n = len(q)
    theta = mean(q)
    corr = [mean(a[i] * a[(i+j) % n] for i in range(n)) for j in range(1, n+1)]
    direct = mean(v * (v - w) for v, w in zip(a, u))
    assert direct >= min(1/A**2, 1/B**2)
    assert direct == corr[-1] - delta * periodic_sum(corr, rho)
    assert direct == (1+rho)/(2*rho) * mean(v*v - w*w for v, w in zip(a, u))
    w = []
    terms = []
    for j in range(1, n+1):
        frac = (j*theta) % 1
        w.append(frac*(1-frac))
        terms.append(min(distance(j*theta), distance(theta)))
        square = mean(sum((a+a)[i:i+j])**2 for i in range(n))
        assert square == j*j*(1/A-S*theta)**2 + S*S*w[-1]
        assert corr[-1] - corr[j-1] == S*S*terms[-1]
    assert direct == S*S/(2*rho)*((1+rho)*w[0] - delta**3*periodic_sum(w, rho))
    assert direct == S*S*delta*periodic_sum(terms, rho)
    if n == 2:
        assert direct == (A+B)**2/(2*A*A*B*B*(1+rho))
    return 0 in u


def cycles():
    # Up to cyclic shift, keep primitive words only.
    counts = [0, 0, 0]
    for rho in [F(2, 3), F(3, 4), F(9, 10), F(99, 100)]:
        for n in range(2, 10):
            for q in product((0, 1), repeat=n):
                if any(q >= q[j:] + q[:j] for j in range(1, n)):
                    continue
                lo, hi = brackets(q, rho)
                if lo > hi:
                    continue
                counts[0] += 1
                for t in sorted({lo, hi, (lo+hi)/2}):
                    if 0 < t < 1:
                        tied = evaluate(q, rho, t)
                        assert tied == (t in (lo, hi))
                        counts[1] += 1
                        counts[2] += tied
    assert counts[0] > 0 and counts[2] > 0
    print("OK period <= 9: admissible (word, rho), tests, tests with ties:", *counts)


def face():
    A, B, C, D = ((F(-1), F(0)), (F(0), F(0)),
                  (F(-2), F(1,100)), (F(0), F(1,10)))
    vertices = A, B, C, D
    x = F(-6,100), F(8,100)
    assert x == tuple((30*C[i]+797*D[i]+173*B[i])/1000 for i in range(2))
    def f(z):
        return (z[0]+F(1,20))**2/2 + z[1]+z[1]**2/2
    def grad(z):
        return z[0]+F(1,20), 1+z[1]
    def dot(z, w):
        return sum(a*b for a, b in zip(z, w))
    def oracle(z):
        return sorted(vertices, key=lambda v: dot(grad(z), v))
    assert oracle(x)[0] == B and oracle(B)[0] == C
    assert all(f(B) < f(v) for v in [A,C,D])
    assert dot(grad(x), x) == F(87,1000)
    # e < 3 and ||grad(x)|| <= ||grad(x)||_1
    assert 3*(1+sum(map(abs,grad(x))))*dot(x,x) < dot(grad(x),x)
    print("OK first visit to face, subsequent escape")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    face()
    cycles()
