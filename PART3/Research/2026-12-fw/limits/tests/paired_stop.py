"""Two starts sharing the same Frank-Wolfe tail on a tetrahedron.

Use --mp for an independent 60-digit run in the three original coordinates
through the first hits at 1e-6. The main calculation uses only Python's
standard library. Indices count transitions, with the initial point at 0.
"""
import argparse
from math import e, exp, log, sqrt
import sys

EPS = (1e-5, 1e-6, 1e-7, 1e-8)
R = 1 / 16


def tail():
    # T takes a full step to B and supplies the exact lower bound 0.
    # B has no such prior bound. Keep min(G-h) along its own trajectory.
    u, y = 1.2 * exp(-12), R
    assert 2 * e * (u*u + 2*R*R) < R
    lower_error = float("inf")
    limits = EPS + (0.,)
    nh, nu, ng = [], [], []
    target_h = target_u = target_g = limits[0]
    power = 10
    print("B: k  k*log(k)*G  k*log(k)^2*h  (natural log)")
    for k in range(50_000_001):
        a = .75 / y
        E = exp(-a)
        q = a * E
        h = .5 * u*u + E
        d = 1 + u
        G = u*d + q
        if G - h < lower_error:
            lower_error = G - h
        U = h + lower_error
        if k == power:
            ell = log(k)
            print(k, f"{k*ell*G:.8f}", f"{k*ell*ell*h:.8f}", flush=True)
            power *= 10
        if h <= target_h:
            nh.append(k)
            target_h = limits[len(nh)]
        if U <= target_u:
            nu.append(k)
            target_u = limits[len(nu)]
        if G <= target_g:
            ng.append(k)
            if len(ng) == len(EPS):
                assert len(nh) == len(nu) == len(ng)
                return list(zip(nh, nu, ng))
            target_g = limits[len(ng)]
        gy = q / y
        alpha = G / (e * (1 + sqrt(1 + u*u + gy*gy)) * (d*d + y*y))
        # u=|x|. Strict overshoot verifies the alternating oracle choices.
        u = alpha*d - u
        y *= 1 - alpha
        assert u > 0 and y > 0 and lower_error > 0
    raise RuntimeError("Iteration limit reached.")


def direct(rows):
    """Check all four vertex scores and both bounds without reducing the state."""
    from mpmath import mp
    with mp.workdps(60):
        zero, one = mp.mpf(0), mp.mpf(1)
        r, c = one / 16, 3 * one / 4
        delta = 6 * mp.exp(-12) / 5
        T, B = (zero, zero, r), (delta, r, zero)
        V = (B, (one, zero, zero), (-one, zero, zero), T)
        x, y, t = T
        bounds = [-mp.inf, -mp.inf]
        eps = [mp.mpf("1e-5"), mp.mpf("1e-6")]
        found = [[None] * 6 for _ in eps]
        for k in range(rows[1][2] + 2):
            E = mp.exp(-c/y) if y else zero
            gy = c*E/(y*y) if y else zero
            h = x*x/2 + E + t
            scores = (delta*x + r*gy, x, -x, r)
            i = min(range(4), key=scores.__getitem__)
            if k:
                assert scores.count(scores[i]) == 1 and i == (2 if k % 2 else 1)
            else:
                assert scores.count(zero) == 3 and i == 0
            dx, dy, dt = V[i][0] - x, V[i][1] - y, V[i][2] - t
            G = -(x*dx + gy*dy + dt)
            bounds[0] = max(bounds[0], h - G)
            assert bounds[0] == zero
            if k:
                bounds[1] = max(bounds[1], h - G)
                values = (h, h-bounds[1], G, h, h-bounds[0], G)
                for tol, hit in zip(eps, found):
                    for j, val in enumerate(values):
                        if hit[j] is None and val <= tol:
                            hit[j] = k - int(j < 3)
            M = mp.e * (1 + mp.sqrt(1 + x*x + gy*gy))
            alpha = min(one, G / (M * (dx*dx + dy*dy + dt*dt)))
            if k == 0:
                assert alpha == one and G == h == r
            x, y, t = x + alpha*dx, y + alpha*dy, t + alpha*dt
        for hit, (h, u, g) in zip(found, rows):
            assert hit == [h, u, g, h+1, h+1, g+1], hit
        print("All 12 first hits at 1e-5 and 1e-6 match the 60-digit 3D run.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp", action="store_true", help="also check with mpmath")
    args = parser.parse_args()
    rows = tail()
    print("eps  B(N_h N_U N_G)  T(N_h N_U N_G)")
    for tol, (h, u, g) in zip(EPS, rows):
        print(f"{tol:.0e}", h, u, g, h+1, h+1, g+1, flush=True)
    if args.mp:
        direct(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
