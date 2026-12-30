"""Two strict cycles on a probability simplex. Only the standard library is needed.

python quadratic.py                # exact verification with Fraction
python quadratic.py --orbits 120000  # also run the original FW steps (Decimal)
"""
import argparse
from decimal import Decimal as D, localcontext
from fractions import Fraction as F

PI = tuple(F(a, 19) for a in (1, 6, 12))
WORDS = ("012121", "021121")
STARTS = ((F(-2, 40), F(-1, 40), F(3, 40)), (F(-1, 15), F(1, 15), F(0)))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def axpy(x, a, y):
    return tuple(u + a*v for u, v in zip(x, y))


def norm2(x):
    return dot(x, x)


def unit(i):
    return tuple(F(int(j == i)) for j in range(3))


V = [axpy(unit(i), -1, PI) for i in range(3)]
B = [norm2(v) for v in V]


def advance(u, i):
    coeff = (1 - dot(u, V[i])) / (3*B[i])
    return axpy(u, coeff, V[i]), coeff


def cycle_map(word, u):
    for i in map(int, word):
        u, _ = advance(u, i)
    return u


def fixed_point(word):
    # The tangent plane has basis e_0-e_2 and e_1-e_2.
    origin = (F(0),)*3
    c = cycle_map(word, origin)
    columns = [axpy(cycle_map(word, unit(i)), -1, c) for i in range(3)]
    p = axpy(columns[0], -1, columns[2])
    q = axpy(columns[1], -1, columns[2])
    det = (1-p[0])*(1-q[1]) - p[1]*q[0]
    assert det != 0
    x = ((1-q[1])*c[0]+q[0]*c[1])/det
    y = (p[1]*c[0]+(1-p[0])*c[1])/det
    # Subtract the squared contribution of the normalized all-ones vector.
    frob2 = sum(map(norm2, columns)) - 1
    return (x, y, -x-y), frob2


def check(word, center, number):
    initial, frob2 = fixed_point(word)
    assert sum(initial) == sum(center) == 0
    assert 0 < frob2 < F(12, 25) and frob2 < F(7, 10)**2
    distance2 = norm2(axpy(initial, -1, center))
    assert distance2 < F(1, 200)**2
    margins, gaps, steps, sizes = [], [], [], []
    u = initial
    for i in map(int, word):
        margins.append(min(u[j]-u[i] for j in range(3) if j != i))
        gaps.append(1-dot(u, V[i]))
        sizes.append(norm2(u))
        u, coeff = advance(u, i)
        steps.append(coeff)
    assert u == initial
    assert max(sizes) < F(641, 1000)**2
    assert min(margins) > F(19, 1000)
    assert min(gaps) > 1
    H = len(word) / sum(steps)
    T = H * min(gaps)
    exact = (F(67333055408352, 55140463009045), F(427532112576, 351213140185))
    assert H == exact[number]
    assert min(steps) < max(steps) and min(gaps) < max(gaps)
    print("word", word)
    print("fixed point", " ".join(map(str, initial)))
    print("squared initial distance", distance2)
    print("squared Frobenius norm", frob2)
    print("max squared norm", max(sizes), "min margin", min(margins))
    print("sum D", sum(steps))
    print("constant k*h", H, f"{float(H):.12f}")
    print("constant eps*N_G and eps*N_U", T, f"{float(T):.12f}")
    return H, T


def check_bounds():
    # Bound for ||v||, the change in M and the error in the reciprocal increment.
    rmin, rmax = F(12, 25), F(6, 5)
    assert rmin*rmin < min(B) <= max(B) < rmax*rmax
    zmax, radius = F(1, 10000), F(1, 100)
    assert F(4, 3) + F(2, 3)**2 < 2
    assert F(11, 4)*(1 + zmax) < 3  # e < 11/4
    assert 2*(3+3*zmax)-1 < F(51, 10)
    assert F(51, 10)*F(2, 3) == F(17, 5)
    # E/z <= 3*r^2 + 17*r/5 - 1 + (2+3*zmax)*2*zmax
    # r <= r^2+1/4 gives E/z < 7*r^2. The lower bound is -1.
    assert 3 + F(17, 5) < 7
    assert F(17, 20)-1 + (2+3*zmax)*2*zmax < 0
    assert 7*rmin*rmin > 1
    assert 3-7*zmax > F(29, 10)
    assert 1/(3*rmin) + F(2, 9) < 1
    assert (2/rmin+7)/F(29, 10) < 4
    # At the first six states the word is forced, and six steps map the
    # closed radius-1/100 disk strictly into itself.
    err = radius + 5*4*zmax
    assert err == F(12, 1000)
    assert F(641, 1000) + err < F(2, 3)
    assert 2*err**2 < F(19, 1000)**2
    assert F(7, 10)*radius + 6*4*zmax < radius
    assert min(PI) - zmax*(F(2, 3)+F(1, 3)) > 0
    assert norm2(axpy(STARTS[0], -1, STARTS[1])) < F(1, 8)**2
    assert F(1, 8)/25 == F(1, 200)
    print("OK exact neighborhood and step bounds")


def to_decimal(a):
    return D(a.numerator) / a.denominator


def orbit(word, center, count):
    # Work in the four original coordinates. No limit map is used.
    with localcontext() as ctx:
        ctx.prec = 40
        e = D(1).exp()
        z = D("0.0001")
        target = [to_decimal(a) for a in PI] + [D(0)]
        x = [target[j]+z*(to_decimal(center[j])-D(1)/3) for j in range(3)] + [z]
        eps = D("0.00001")
        lower = D("-Infinity")
        hits = [None]*3
        for k in range(count+1):
            delta = [a-b for a, b in zip(x, target)]
            h = x[3]+dot(delta, delta)/2
            g = delta[:3]+[1+x[3]]
            i = min(range(4), key=g.__getitem__)
            assert i == int(word[k % 6])
            assert all(g[j] > g[i] for j in range(4) if j != i)
            d = [-a for a in x]
            d[i] += 1
            gap = -dot(g, d)
            lower = max(lower, h-gap)
            U = h-lower
            for j, value in enumerate((h, gap, U)):
                if hits[j] is None and value <= eps:
                    hits[j] = k
            if k == count:
                break
            M = 3 + e*(dot(g, g).sqrt()-1)
            alpha = min(D(1), gap/(M*dot(d, d)))
            assert 0 < alpha < 1
            x = axpy(x, alpha, d)
        print("orbit", word, "steps", count, "eps", eps, "first h,G,U", *hits)
        print("k*h", f"{count*h:.12f}", "z", f"{x[3]:.12E}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbits", type=int, default=0, metavar="N",
                        help="also take N steps on each original trajectory")
    args = parser.parse_args()
    check_bounds()
    constants = [check(w, u, i) for i, (w, u) in enumerate(zip(WORDS, STARTS))]
    assert constants[0][0] > constants[1][0]
    assert constants[0][1] < constants[1][1]
    if args.orbits > 0:
        for w, u in zip(WORDS, STARTS):
            orbit(w, u, args.orbits)
