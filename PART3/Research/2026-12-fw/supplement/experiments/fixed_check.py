"""Frank-Wolfe on |x|**4 <= y <= 1, f = y + x**2 / 2.

Run 'python fixed_check.py' with Python 3.10+ and no external packages.
The rational estimates verify the invariant interval for both steps.
The subsequent Decimal experiment uses Cartesian coordinates and the
original linear oracle. It illustrates the limits, not a proof of them.
"""

from decimal import Decimal as D, localcontext
from fractions import Fraction as Q


def verify_bounds():
    lo, hi, delta, error = Q("0.9"), Q("1.08"), Q("0.01"), Q("0.00004")
    assert lo**3 < Q(3, 4) and hi**3 > Q(5, 4)
    assert 25 * delta**3 / lo**2 < error
    assert max(5 / x**2 + 3 * x**2 for x in (lo, hi)) < 9
    assert 5 / ((1 + error) * (hi + 4 * delta * hi**3) ** 2) > 3
    assert 9 * (1 - lo**4 / 5) < 8 and 3 * (1 - hi**4 / 5) > 2
    assert 5 / (4 * hi) - Q(5, 16) > Q(".84")
    assert 5 / (4 * lo) - Q(3, 16) < Q("1.202")
    assert 5 / (12 * lo**4) + Q(1, 4) < Q(".9")
    assert 4 * lo**2 > 3
    assert 6**4 < Q("6.2")**4 * (1 - 8 * delta)
    assert (Q(".84") / (1 + 4 * delta * hi**2) - error * Q(5, 4)) / (1 + error) > Q(".79")
    assert Q("1.202") / ((1 + 3 * delta) * (1 - Q("6.2") * delta)) < Q(5, 4)
    assert Q(".004")**4 < Q(".0005") < 1
    assert Q(".0005") == 5 * Q(".1")**4 and Q(".004") == 4 * Q(".1")**3
    print("Rational estimates for the invariant interval verified.")


def positive_cuberoot(a):
    """Newton's iteration on Decimal, with a binary64 initial estimate."""
    h = D.from_float(float(a) ** (1 / 3))
    for _ in range(3):
        h = (2 * h + a / (h * h)) / 3
    return h


def simulate(method, checkpoints):
    x, y = D(".004"), D(".0005")
    C, J = D(16) / 5, -D(36) / 25
    trial = D(2)
    print("\n" + method)
    print("       k          k^2 h_k          k^2 G_k             J_k               D_k")
    for k in range(max(checkpoints) + 1):
        sx = -positive_cuberoot(abs(x) / 4).copy_sign(x)
        dx, dy = sx - x, sx**4 - y
        gap = -(x * dx + dy)
        if method == "exact":
            alpha = gap / (dx * dx)
        else:
            trial /= 2
            while True:
                alpha = min(D(1), gap / (trial * (dx * dx + dy * dy)))
                change = -alpha * gap + (alpha * dx)**2 / 2
                model = -alpha * gap + trial * alpha**2 * (dx * dx + dy * dy) / 2
                if change <= model:
                    break
                trial *= 2
            assert trial == 1
        xn, yn = x + alpha * dx, y + alpha * dy
        assert 0 < alpha < 1 and x * xn < 0 and 0 < yn < y
        if k in checkpoints:
            z = (5 / y).sqrt()
            next_z = (5 / yn).sqrt()
            jk = z * ((next_z - z) / C - 1)
            dk = z - J * z.ln() - C * k
            h = y + x * x / 2
            print(f"{k:8d} {k*k*h:16.10f} {k*k*gap:16.10f} {jk:16.10f} {dk:17.10f}")
        x, y = xn, yn


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to retain all checks.")
    verify_bounds()
    with localcontext() as context:
        context.prec = 48
        for rule in ("exact", "short and backtracking"):
            simulate(rule, {100, 1000, 10_000, 100_000, 1_000_000})
        print("\nLimits", D(125) / 256, D(25) / 32, -D(36) / 25)
