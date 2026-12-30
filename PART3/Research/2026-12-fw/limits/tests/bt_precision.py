"""Diabetes, Appendix D. Sensitivity to equality in adaptive backtracking.

Use OPENBLAS_NUM_THREADS=1. 'values' repeats the original binary64 test.
'accept' and 'reject' impose diag(H)=1 and compare directional curvature
with M. Both count one f evaluation per trial, including rejected trials.
The 'first_residual' column gives LHS-RHS in 'values', rho-M otherwise.
'ties' counts equalities in backtracking only. Q counts all gradient/LMO
queries, including the final one. N_U is tracked for FW and BLOCK only.
For curvature tests min_margin records the smallest nonzero |rho-M|,
left empty if every trial was a tie.
HALVE and PROBE start at width 1. --extended checks the two curvature
variants again from raw data with np.longdouble, where supported.
"""
import argparse
import csv
from collections import namedtuple
from pathlib import Path
from statistics import median

import numpy as np
from sklearn.datasets import load_diabetes

TOL = 1e-4
METHODS = ("FW", "BLOCK", "HALVE", "PROBE")
State = namedtuple("State", "x f s gap")
Result = namedtuple("Result", "M_0 ties N_U queries f_calls gap first_residual min_margin")


def model(extended=False):
    A, y = load_diabetes(return_X_y=True, scaled=not extended)
    m = len(y)
    assert A.shape == (442, 10)
    if extended:
        if np.finfo(np.longdouble).eps >= np.finfo(float).eps:
            raise RuntimeError("Extended precision unavailable on this platform.")
        A, y = A.astype(np.longdouble), y.astype(np.longdouble)
        A = (A - A.mean(axis=0)) / A.std(axis=0)
    else:
        A = A * np.sqrt(m)
    y = (y - y.mean()) / y.std(ddof=0)
    H = A.T @ A / m
    assert np.max(abs(H.diagonal() - 1)) < 1e-13
    return H, A.T @ y / m, .5 * (y @ y) / m


def solve(H, c, c0, R, init, method, test):
    if test != "values":
        H = H.copy()
        np.fill_diagonal(H, 1.)
    M, first_M, first_residual, margin = init, None, None, np.inf
    queries = values = ties = 0

    def value(x):
        nonlocal values
        values += 1
        z = x[:-1]
        return c0 + (.5 * (H @ z) - c) @ z + .25 * x[-1]

    def query(x, F):
        nonlocal queries
        queries += 1
        assert queries <= 300001 and np.linalg.norm(x[:-1], 1) <= x[-1] + 1e-11
        g = H @ x[:-1] - c
        j = int(np.argmax(abs(g)))
        s = np.zeros_like(x)
        if abs(g[j]) > .25:
            s[j], s[-1] = -R * np.sign(g[j]), R
        d = s - x
        G = -(g @ d[:-1] + .25 * d[-1])
        assert G >= -1e-12
        return State(x, F, s, max(G, 0.))

    def advance(u):
        nonlocal M, first_M, ties, first_residual, margin
        x, F, s, G = u
        d = s - x
        z = d[:-1]
        norm2 = z @ z + d[-1] * d[-1]
        if test != "values":
            rho = z @ (H @ z) / norm2
            assert first_M is not None or rho == .5
        M /= 2
        while True:
            a = min(1., G / (M * norm2))
            raw = s if a == 1 else x + a * d
            new = value(raw)
            if test == "values":
                # Preserve both original evaluation orders.
                b = .5 * M * a * a if method in ("FW", "BLOCK") else .5 * M * a**2
                diff = new - (F - a * G + b * norm2)
            else:
                diff = rho - M
                if diff == 0:
                    assert np.count_nonzero(z) == 1 and abs(d[-1]) in (0., max(abs(z)))
                else:
                    margin = min(margin, abs(diff))
            if first_residual is None:
                first_residual = diff
            ties += int(diff == 0)
            if diff < 0 or (diff == 0 and test != "reject"):
                if first_M is None:
                    first_M = M
                return raw, new, a
            M *= 2
            assert M < 1e5

    x = np.zeros(11, dtype=c.dtype)
    u = query(x, value(x))
    lower, N_U = -np.inf, None
    width, count = 1, 0
    while True:
        if method in ("FW", "BLOCK"):
            lower = max(lower, u.f - u.gap)
            if N_U is None and u.f - lower <= TOL:
                N_U = queries - 1
        if u.gap <= TOL:
            return Result(first_M, ties, N_U, queries, values, u.gap,
                          first_residual, None if margin == np.inf else margin)
        if count == 0:
            threshold, q, full = u.gap / 2, 0., False
        x, F, a = advance(u)
        if method == "FW":
            u = query(x, F)
            continue
        count += 1
        full = full or a == 1
        q = (1 - a) * q + a
        y = u.s if count == 1 else (1 - a / q) * y + (a / q) * u.s
        if method == "BLOCK":
            if count == width:
                Fy = value(y)
                if Fy <= F:
                    x, F = y, Fy
                width, count = 2 * width, 0
            u = query(x, F)
            continue
        u = query(x, F)
        if u.gap <= threshold or (method == "HALVE" and u.gap <= TOL):
            count = 0
            continue
        if count < width:
            continue
        if not full:
            v = query(y, value(y))
            if method == "HALVE":
                u = v
            else:
                # The trial path shares the same sequence of M estimates.
                base, steps = v.gap, 0
                while v.gap > u.gap and steps < width:
                    x, F, _ = advance(v)
                    v = query(x, F)
                    steps += 1
                    if v.gap <= base / 2:
                        base, steps = v.gap, 0
                if v.gap == 0 or (v.gap <= u.gap and v.f <= u.f):
                    u = v
        width, count = 2 * width, 0


def summary(test, init, groups):
    first = groups["FW"]
    if init != "both":
        signs = [np.sign(r.first_residual) for r in first]
        margins = [r.min_margin for runs in groups.values() for r in runs if r.min_margin]
        print(test, init, "first FW residual (-/0/+)", *(signs.count(i) for i in (-1, 0, 1)),
              "min nonzero |rho-M|", min(margins, default="-"))
    for method, runs in groups.items():
        Q = [r.queries for r in runs]
        d = [x - y.queries for x, y in zip(Q, first)]
        stats = (sum(t < 0 for t in d), d.count(0), sum(t > 0 for t in d))
        r = runs[39]
        row = () if init == "both" else (r.M_0, r.N_U, r.queries, r.f_calls)
        print(test, init, method, median(Q), max(Q), sum(Q),
              sum(t.f_calls for t in runs), "/".join(map(str, stats)), *row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = model()
    if args.extended:
        extra = model(extended=True)
    print("test init method median_Q max_Q sum_Q sum_f fewer/equal/more_vs_FW",
          "R=.4(M_0 N_U Q f)")
    with (args.out / "bt_precision.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["test", "init", "R", "method", *Result._fields])
        for test in ("values", "accept", "reject"):
            combined = {m: [] for m in METHODS}
            for init in (1., 1.26):
                groups = {m: [] for m in METHODS}
                for method in METHODS:
                    for j in range(1, 101):
                        r = solve(*data, j / 100, init, method, test)
                        if args.extended and test != "values":
                            check = solve(*extra, np.longdouble(j) / 100,
                                          np.longdouble(str(init)), method, test)
                            assert r[1:5] == check[1:5], (test, init, j, method, r, check)
                        writer.writerow([test, init, j / 100, method, *r])
                        groups[method].append(r)
                    combined[method].extend(groups[method])
                summary(test, init, groups)
            summary(test, "both", combined)
    if args.extended:
        print("Extended precision: ties, N_U, Q, f matched in all 1600 control runs.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    main()
