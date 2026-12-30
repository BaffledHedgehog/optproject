"""Exact exponent checks for the appendix on Hölder-continuous Hessians.

Python 3.10+, standard library only. Run with
    python3 holder_check.py > holder_check.txt

Lower-case scale variables represent EXPONENTS relative to R -> 0.
For example S=R**z and d=R**r, so S<=d iff z>=r. Fixed positive
multipliers do not affect exponents. The grid checks algebra and branch
conditions, not the analytic lemmas or the existence of trajectories.
"""
from collections import Counter
from fractions import Fraction as F


def check(ok, claim):
    if not ok:
        raise AssertionError(claim)


def triples():
    # Include equality and both sides of each boundary. In particular
    # nu*a=2 is relevant only when q>2+nu, but test it elsewhere too.
    tiny = F(1, 10**10)
    unit = {F(i, 20) for i in range(1, 21)}
    unit.update((tiny, 1-tiny, F(1, 3), F(2, 3)))
    fixed = {F(2)+F(i, 10) for i in range(21)}
    fixed.update(map(F, (5, 6, 8, 10, 20, 50, 100, 1000, 10**6, 10**12)))
    fixed.update((2+tiny, 2+tiny**2, 2+F(1, 1000)))
    for g in sorted(unit):
        for v in sorted(unit):
            critical = 1+2*(1+v)/(v*(2+v-g))
            grid = fixed | {2+v/2, 2+v, 2+v*(1-tiny), 2+v*(1+tiny),
                            critical-tiny, critical, critical+tiny}
            for q in sorted(grid):
                yield q, g, v


def mass(q, a, r):
    # Exponent of M(R**r) = R**q * (R / R**r)**(a+1-q).
    return q+(1-r)*(a+1-q)


def transfer(q, g, v, p, a, z, ell, r):
    """The two cut-offs of the lift and the parameters of the cycles."""
    w = (q-1)/(1+v)                 # w_*
    s = r*w                         # s
    m = mass(q, a, r)               # M(d)
    t = m-(q-1)*r                   # T
    n = r-t                         # N=d/T
    k = p-2*r                       # kappa is between b/d^2 and 2b/d^2
    tau = (p-2-v)/(1+v)
    check(w > 1 and w > s > 1, "w_* < s < R")
    check(p == q+(w-1)*(1-g), "b=R^q (w_*/R)^(1-gamma)")
    check(m == p+(g-1)*(s-1), "M=b (s/R)^(gamma-1)")
    check(m == q+(w-s)*(1-g), "M/R^q=(w_*/s)^(1-gamma)")
    check(q <= m <= p and ((q < m < p) == (g < 1)), "b <= M <= R^q")
    check(t >= s and t >= z, "T <= s and T <= S")
    check((t == s) == (g == 1 and r == ell), "T=s boundary")
    check(t == 1+a*(1-r), "T=R (R/d)^a")
    check(m+n == q*r and n == (a+1)*(r-1) < 0, "MN=d^q, N=W -> infinity")
    check(k+2*n == p-2*t > 0, "kappa N^2 = O(b/T^2) = o(1)")
    check(q+w-1 == (2+v)*w, "R^q (w_*/R) / w_*^(2+nu)")
    check(m+s-t == (2+v)*s, "M(s/T) / s^(2+nu)")
    check(m+s-1 >= (2+v)*s, "M(s/R) / s^(2+nu) bounded")
    check(p-tau-2 == v*(tau+1) > 0, "b/(tau R^2) vanishes")
    check(p-(1+v)*tau-(2+v) == 0, "b/(tau^(1+nu) R^(2+nu))")
    # V=sqrt(b/tau), H=sqrt(tau/kappa), v_0=tau/(2H).
    V, H = (p-tau)/2, (tau-k)/2
    check(V+H == r and V+tau-H == (p+k)/2 > 1, "VH ~ d, Vv_0=o(R)")
    if r == ell:
        check(t == z and n == r-z, "T=S and B ~ L/S")
        check(p-(2+v)*t == 0, "bounded Holder multiplier b/S^(2+nu)")
        check(tau+n == (z-1)*(1/(1+v)-1/a) > 0, "tau B -> 0")
        check(k+2*n == v*z, "kappa B^2 ~ S^nu")
        if g == 1:
            check(tau+n == (z-1)*(q-2-v)/((1+v)*(q-1)), "convex tau B")
            check(p+n == q*ell, "convex b B ~ L^q")
    else:
        check(v*a > 2 and r < ell and t > z, "D_*>L implies T<S")
        check(n == (2+v-p)/2, "N=sqrt(R^(2+nu)/b)")
        check(k+2*n == 2+v-2*r > v, "kappa N^2 ~ R^(2+nu)/D_*^2")
        check(tau+n == (p-2-v)*(1-v)/(2*(1+v)) >= 0, "tau N bounded")
        check((tau+n == 0) == (v == 1), "tau N boundary")
        # In this branch a nonlinear term b*a(t) at scale T requires
        # modification; its Hölder multiplier would diverge.
        check(p-(2+v)*t < 0, "b/T^(2+nu) grows in the second branch")


def upper(q, g, v):
    check(q >= 2 and 0 < g <= 1 and 0 < v <= 1, "domain")
    p = q+max(q-2-v, F(0))*(1-g)/(1+v)
    a = (q-1)*(2+v-g)/(1+v)
    z = max(F(1), p/(2+v))         # S
    alpha, beta = 1/a, (2+v)/(2*(a+1))
    ell = 1-(z-1)*alpha             # L
    other = 1-(z-1)*beta            # second candidate for D_*
    d = 1-(z-1)*max(alpha, beta)   # D_*
    check(d == min(ell, other) and 0 < d <= ell <= 1 <= z, "S<=R<=L<=D_*")
    check(a >= q-1 and p >= q and (2+v)*z >= p, "a>=q-1, P>=q, S^(2+nu)<=b")
    check((ell < 1) == (q > 2+v), "L>R threshold")
    check((beta-alpha)*2*a*(a+1) == v*a-2, "nu*a=2 threshold")
    check((d < ell) == (q > 2+v and v*a > 2), "D_*>L threshold")
    # Height estimate after the radial Taylor cancellation.
    radial = max(F(0), (1-(2+v)/q)/(1+v))
    check(1+(1-g)*radial == p/q, "t^(1-gamma) m has power P/q in m")
    check((radial > 0) == (q > 2+v), "radial cut-off")
    check((2+v)*(radial+1/q) >= 1+radial, "Taylor remainder vs. t*m")
    # Rates in powers of 1/b. ell is also checked for g<1 as a scale,
    # without inferring convexity or a convex rate for those cases.
    rates = tuple(1-2*r/p for r in (F(1), ell, d))
    check(0 <= rates[0] <= rates[1] <= rates[2] < 1, "order of rates")
    check((rates[0] > 0) == (q > 2), "geometric summation over phases")
    check((2/q-1 < 0) == (q > 2), "geometric summation over gap bands")
    check((1-2/q)+2/q == 1 and (2/q)*q == 2, "Holder interpolation")
    if q <= 2+v:
        check(p == q and z == ell == d == 1, "small-q scales")
        check(rates == ((q-2)/q,)*3, "common small-q power")
    else:
        w = (q-1)/(1+v)
        check(p == a+g and p == q+(w-1)*(1-g), "P=a+gamma, b vs. w_*")
        check(ell == q*(1+v)/((q-1)*(2+v)), "closed form for L")
        check(w*ell-1 == (q-2-v)/(2+v) > 0, "t at L")
        check(w*other-1 == (q-2-v)*(a+2)/(2*(1+v)*(a+1)) > 0,
              "t at second candidate")
        check((q-1)+w+g*(1-w) == p, "wedge H(R) power")
        check((q-1)+(g-1)*(1-w) == p-1, "wedge H'(R) power")
        check((q-1)-w == v*w > 0, "wedge Hessian amplitude vs. Holder radius")
        if g == 1:
            check(rates[1] == 1-2*(1+v)/((2+v)*(q-1)), "convex exact-search rate")
        for r in sorted({ell, d}):
            transfer(q, g, v, p, a, z, ell, r)

    for r in sorted({F(1), ell, d, (1+d)/2}):
        m = mass(q, a, r)
        check(m-(q-1)*r == 1+a*(1-r), "M(l)/l^(q-1)")
        if q > 2+v:
            t = r*(q-1)/(1+v)-1
            check(t > 0 and p+(g-1)*t == m, "admissible t and b t^(gamma-1)")
            check((t+1)*(1+v) == (q-1)*r, "(t R)^(1+nu) = l^(q-1)")
        delta = m-(q-1)*r
        power = 2*r+v*delta
        check(power == 2+v+(2-a*v)*(r-1), "l^2 delta^nu")
        check(power >= p+2*(d-1)*(a+1), "l^2 delta^nu = O(b W^2) for D_*")
    for r in sorted({ell, d}):
        m = mass(q, a, r)
        W = q*r-m
        check(W == (r-1)*(a+1) <= r-z <= 0, "W=(d_0/R)^(a+1)>=d_0/S")
        check(m >= z+(q-1)*r and (m == z+(q-1)*r) == (r == ell),
              "M(d_0)<=S d_0^(q-1)")
        check(m-z >= (q-1)*r and q >= q*r, "chord and block scales")
        pieces = 2*(a+1)*(r-1)     # number of retained pieces is O(W^2)
        factor = m-q*r             # factor M(d_0)/d_0^q on each piece
        check(pieces/2+factor == pieces+2*factor == 0, "block Cauchy and Young factors")
    W_L = (ell-1)*(a+1)
    check((z-ell)*(2+v)/(1+v) <= -2*W_L, "convex exceptional-step budget")
    W_D = (d-1)*(a+1)
    check(2+v-p >= (1-z)*(2+v) >= 2*W_D, "R^(2+nu)/b <= (R/S)^(2+nu) <= W^2")
    if v*a <= 2:
        check(d == ell and 1+a*(1-ell) == z, "branch nu*a<=2")
        check(2*ell+v*z >= p+2*W_D, "L^2 S^nu <= b W^2")
    else:
        check(2-a*v < 0 and d == other, "branch nu*a>2")
    # Substitute nu=0 independently and compare with the earlier theorem.
    p0, a0 = q+(q-2)*(1-g), (q-1)*(2-g)
    d_zero = 1-(p0/2-1)*max(1/a0, 1/(a0+1))
    check(2*d_zero == q/(q-1) and p0 == a0+g, "formal nu=0 limit")
    check(rates[0] <= 1-2/p0 and rates[2] <= 1-q/((q-1)*p0),
          "no loss vs. the bounded-Hessian rates")
    return p, a, z, ell, d, rates


def main():
    regimes = Counter()
    sample = {(F(4), F(1), F(1)): (F(1, 2), F(5, 9), F(9, 16)),
              (F(3), F(1, 2), F(1)): (F(1, 3),)*3,
              (F(4), F(1, 2), F(1, 2)): (F(5, 9), F(29, 45), F(29, 45)),
              (F(4), F(1, 2), F(1)): (F(9, 17), F(89, 153), F(191, 323))}
    rows = {}
    for q, g, v in triples():
        try:
            p, a, z, ell, d, rates = upper(q, g, v)
        except AssertionError as exc:
            raise AssertionError(f"q={q}, gamma={g}, nu={v}: {exc}") from exc
        regimes["all"] += 1
        if q == 2:
            regimes["q=2"] += 1
        elif q < 2+v:
            regimes["2<q<2+nu"] += 1
        elif q == 2+v:
            regimes["q=2+nu"] += 1
        else:
            key = "nu*a<2" if v*a < 2 else "nu*a=2" if v*a == 2 else "nu*a>2"
            regimes[key] += 1
            if g < 1:
                regimes["transfer L"] += 1
                regimes["transfer D_*>L"] += int(d < ell)
        if (q, g, v) in sample:
            rows[q, g, v] = (p, a, z, ell, d, *rates)
    check(regimes["all"] >= 10000 and len(rows) == len(sample), "grid coverage")
    print("Exact rational checks of scale exponents (Python fractions.Fraction)")
    print("Grid: q in [2,10^12], gamma and nu in [10^-10,1].")
    print("Both sides of q=2+nu and nu*a=2 and the boundaries were tested.")
    print("Distinct triples:", regimes["all"])
    for key in ("q=2", "2<q<2+nu", "q=2+nu", "nu*a<2", "nu*a=2", "nu*a>2"):
        check(regimes[key] > 0, f"empty regime {key}")
        print(f"  {key if key.startswith(('q','2')) else 'q>2+nu, '+key:<19} {regimes[key]}")
    for key in ("transfer L", "transfer D_*>L"):
        check(regimes[key] > 0, f"empty regime {key}")
        print(f"  gamma<1, {key:<15} {regimes[key]}")
    print("Scale columns give powers of R. Rate columns give powers of 1/b.")
    print("q gamma nu | P_nu a | S L D_* | R^2/b L^2/b D_*^2/b")
    for key, expected in sample.items():
        row = rows[key]
        check(row[-3:] == expected, f"sample {key}")
        print(*key, "|", *row[:2], "|", *row[2:5], "|", *row[5:])
    print("L^2/b is the first-derivative-zero rate, also the convex exact rate at gamma=1.")
    print("Transfer examples, all columns after d are powers of R.")
    print("q gamma nu | d | M(d) w_* s T N kappa*N^2")
    for (q, g, v), (p, a, z, ell, d, *_) in rows.items():
        if q <= 2+v or g == 1:
            continue
        for label, r in (("L", ell), ("D_*", d)):
            if label == "D_*" and d == ell:
                continue
            m = mass(q, a, r)
            w, t = (q-1)/(1+v), m-(q-1)*r
            print(q, g, v, "|", label, "|", m, w, r*w, t, r-t, p-2*t)
    print("All checks passed on this finite grid. No trajectory was simulated.")


if __name__ == "__main__":
    main()
