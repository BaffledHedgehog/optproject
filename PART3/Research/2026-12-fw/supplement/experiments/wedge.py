"""Experiments for the wedge and the quadratic support example.

Run: python wedge.py          Python 3.10+; standard library only.
Part I is a binary64 simulation of every step, in scaled coordinates.
Part II finds rational starts by decimal bisection and then encloses
all 128 transitions independently, with integer arithmetic.
"""

from decimal import Decimal as D, localcontext
from math import e, isqrt, sqrt


def wedge(q, gamma, j, rule):
    p = q + (q - 2) * (1 - gamma)
    rho = 2.0**(-j)  # R**(p-2)
    R = rho ** (1 / (p - 2))
    b = rho * R * R
    slope = R ** (q - 1)
    hp = slope * (1 + R / slope) ** (gamma - 1)
    cutoff = hp * R / b
    assert abs(cutoff - (1 + slope / R) ** (gamma - 1)) < 1e-12
    # U = (y - slope * R)/b and V = R*z/b retain the small excess
    # over the lower face and the sign of z without cancellation.
    U, V = 80.0, 80.0 / (4 * e - 1)
    old_m = 2.0
    limit = ((2 * e if rule == "variable" else 1) - 0.5) / 80
    n = 0
    margin = float("inf")
    while U + 0.5 * rho * V * V > 40.0:
        assert 30 <= U <= 80 and slope * R + b * U <= 1
        v = abs(V)
        assert v * rho <= 1 and 0.09 <= v / U <= 2
        if rule == "variable":
            assert 0.095 <= v / U <= 0.11
        # Compare both lower vertices at x=R and the origin, after
        # dividing the linear objectives by b. The y coefficient is 1.
        minus, plus = cutoff - V, cutoff + V
        if minus < min(0.0, plus):
            sign = -1
        elif plus < min(0.0, minus):
            sign = 1
        else:
            raise AssertionError("LMO did not select a unique lower vertex")
        margin = min(margin, v - cutoff)
        assert sign * V < 0 and margin > 0
        dz = sign - rho * V
        g = U - V * dz                        # FW gap divided by b
        l2 = (R * rho * U)**2 + dz * dz       # direction norm squared / R^2
        if rule == "short":
            m = 1.0
        elif rule == "variable":
            m = e * (1 + sqrt(1 + (hp - slope)**2 + (R * rho * V)**2))
        elif rule == "backtracking":
            m = old_m / 2
            # The exact model test on this quadratic segment reduces
            # to (dz)^2 <= m*l2 for every positive trial length.
            while dz * dz > m * l2:
                m *= 2
            assert m == 1
            old_m = m
        else:
            raise ValueError(rule)
        step = rho * g / (m * l2)
        assert 0 < step < 1
        U, V = (1 - step) * U, V + step * dz / rho
        assert sign * V > 0
        n += 1
    assert 30 <= U <= 40 and abs(V) > cutoff
    assert abs(n * rho - limit) < 3 * rho
    return n, margin


def run_wedges():
    print("q>2: each entry counts actual steps to h <= H(R)+40b.")
    print(" j     q  gamma    short       bt  variable     min margin")
    for j in (12, 16, 20, 23):
        counts = []
        margins = []
        for q in (2.5, 3, 4, 6):
            for gamma in (1, 0.5):
                samples = [wedge(q, gamma, j, t) for t in
                           ("short", "backtracking", "variable")]
                a, b, c = (s[0] for s in samples)
                assert samples[0] == samples[1]
                margin = min(s[1] for s in samples)
                print(f"{j:2}  {q:4}  {gamma:5} {a:8} {b:8} {c:9}     {margin:.10f}")
                counts.append((a, c))
                margins.append(margin)
        print("Observed counts", sorted(set(counts)))
        print("Scaled counts", sorted(set((a*2.0**-j, c*2.0**-j) for a, c in counts)))
        print("Smallest normalized oracle margin", min(margins))
    print("Limits", 1/160, (2*e - 0.5)/80)


N = 128
START_DIGITS = 180


def shoot(rule):
    """Find a candidate r0; none of this floating-point search is trusted."""
    with localcontext() as ctx:
        ctx.prec = 225
        e_dec = D(1).exp()
        limit = 2 * e_dec if rule == "variable" else D(1)
        t = 3 * limit - D("1.5")
        center = (t + (t*t + 2*limit).sqrt()) / 2
        width = D(".01")

        def signed_miss(r):
            x2 = D(".000001")
            for k in range(1, N + 1):
                den = 4 if rule == "exact" else 4 + x2 * (r - D(".5"))**2
                m = e_dec * (1 + (1 + x2).sqrt()) if rule == "variable" else 1
                alpha = (r + D("1.5")) / (m * den)
                ratio = (2 * alpha - 1)**2
                r = ((1 - alpha) * r + alpha / 2) / ratio
                x2 *= ratio
                if abs(r - center) > width:
                    break
            return (center - r) if k % 2 else (r - center)

        low, high = center - width, center + width
        assert signed_miss(low) < 0 < signed_miss(high)
        for _ in range(620):
            middle = (low + high) / 2
            if signed_miss(middle) < 0:
                low = middle
            else:
                high = middle
        return int(((low + high) * (10**START_DIGITS) / 2).to_integral_value())


def up(num, den):
    assert num >= 0 and den > 0
    return (num + den - 1) // den


def certify(rule, numerator):
    """Integer endpoints in units of 10^-300, rounded outwards."""
    B = 10**300
    half, three_halves = B // 2, 3 * B // 2
    # Sum 1/i!, i=0..190. The positive tail is below 1/(190*190!).
    s = t = 1
    for i in range(1, 191):
        s, t = i*s + 1, i*t
    el, eh = B*s // t, up(B*(190*s + 1), 190*t)
    ml, mh = (2*el, 2*eh) if rule == "variable" else (B, B)
    tl, th = 3*ml - three_halves, 3*mh - three_halves
    center_lo = (tl + isqrt(tl*tl + 2*ml*B)) // 2
    center_hi = up(th + isqrt(th*th + 2*mh*B) + 1, 2)
    assert B % 10**START_DIGITS == 0
    rl = rh = numerator * (B // 10**START_DIGITS)
    xl = xh = B // 10**6  # bounds on x^2, initially x=1/1000
    max_error = 0
    previous_m = 2 * B
    for k in range(N + 1):
        assert half < rl <= rh and 0 < xl <= xh and rh*xh <= half*B
        error = max(center_hi - rl, rh - center_lo)
        max_error = max(max_error, error)
        assert 1000 * error < B
        if k == N:
            break
        # L = 4 + x^2 (r - 1/2)^2 for the normalized squared norm.
        dl = 4*B + (rl - half)**2 * xl // (B*B)
        dh = 4*B + up((rh - half)**2 * xh, B*B)
        if rule == "exact":
            dl = dh = 4*B
        elif rule == "variable":
            ml = el * (B + isqrt(B*(B + xl))) // B
            mh = up(eh * (B + isqrt(B*(B + xh)) + 1), B)
        elif rule == "backtracking":
            trial = previous_m // 2
            while trial * dh < 4*B*B:
                trial *= 2
            assert trial * dl >= 4*B*B and trial == B
            previous_m = trial
        else:
            assert rule == "short"
        al = (rl + three_halves) * B*B // (mh * dh)
        ah = up((rh + three_halves)*B*B, ml * dl)
        assert 3*B//4 < al <= ah < 17*B//20
        # (1-alpha) r + alpha/2 is increasing in r and decreasing
        # in alpha. The two positive denominators increase with alpha.
        sl, sh = (2*al - B)**2, (2*ah - B)**2
        rl = ((B - ah)*rl + ah*half) * B // sh
        rh = up(((B - al)*rh + al*half) * B, sl)
        xl, xh = xl * sl // (B*B), up(xh * sh, B*B)
    assert error * 10**50 < B
    print(rule, "r0 =", f"{numerator // 10**START_DIGITS}."
          f"{numerator % 10**START_DIGITS:0{START_DIGITS}d}")
    print("  Verified", N, "steps. Max |r_k-r_*| upper bound (rounded up)",
          f"{up(max_error * 10**12, B)}e-12; final error < 1e-50.")


def run_shooting():
    print("\nq=2: independent integer interval verification")
    for rule in ("short", "backtracking", "exact", "variable"):
        certify(rule, shoot(rule))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O: assertions are part of the checks.")
    run_wedges()
    run_shooting()
