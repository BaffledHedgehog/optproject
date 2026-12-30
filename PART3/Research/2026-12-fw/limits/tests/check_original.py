"""Independent 60-digit check of the 24 x 7 counts in original_sets.csv.

Use physical coordinates throughout. Evaluate ReLU via its angular kernel.
Form each restarted point from all the oracle answers in the current block.
A query is one gradient plus one LMO, including the initial and trial calls.
"""
from collections import namedtuple
import csv
from pathlib import Path
from mpmath import mp

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "original_sets.csv"
Case = namedtuple("Case", "key start oracle L0 L1 gamma")
State = namedtuple("State", "x g s gap M")
METHODS = (("FW", 0),) + tuple((m, n) for n in (1, 8, 32) for m in ("HALVE", "PROBE"))
R = mp.mpf


def dot(x, y):
    return x[0]*y[0] + x[1]*y[1]


def diff(x, y):
    return x[0]-y[0], x[1]-y[1]


def ellipse(g, a, b):
    # Axes a,b, center (2,0).
    u, v = a*g[0], b*g[1]
    d = mp.sqrt(u*u + v*v)
    return (2-a*u/d, -b*v/d) if d else (2-a, R(0))


def power(name, j):
    square = name in ("square", "shifted")
    shift = int(name == "shifted")
    left = R("1.25") if name == "left" else R(1)
    w = R(".5") if name == "ellipse" else R(1)
    half = mp.sqrt(7)/4 if name == "left" else R(1)
    minimum = mp.sqrt(mp.sqrt(left*left + shift))
    start = ((R(2), R(".4")+2*shift), (R("2.6"), R("-.25")+2*shift),
             (left, R(".25")))[j-1]

    def oracle(x, tiny):
        X, Y = x
        if square:
            assert 1-tiny <= X <= 3+tiny and abs(Y-2*shift) <= 1+tiny
        else:
            assert (X-2)**2 + (Y/w)**2 <= 1+tiny and X >= left-tiny
            assert name != "right" or X <= R("2.7")+tiny
        radius = mp.sqrt(X*X + Y*Y)
        root = mp.sqrt(radius)
        scale = 1/(2*radius*root)
        g = X*scale, Y*scale
        # The right truncation is inactive because the first derivative is positive.
        if square:
            s = (left, 2*shift + (-half if Y >= 0 else half))
        else:
            s = ellipse(g, R(1), w)
            if name == "left" and s[0] < left:
                s = left, -half if Y >= 0 else half
        return g, s, root-minimum

    return Case(("power", name, str(j)), start, oracle, R(".5"), R("1.5"), R(".75"))


def relu(name, start):
    h = R("1.8")/mp.sqrt(2)
    a, b = {"D05": (R(".5"),)*2, "D125": (R("1.25"),)*2,
            "D18": (R("1.8"),)*2, "ellipse": (R("1.8"), R(".9")),
            "square": (h, h)}[name]
    square = name == "square"
    offset = b if square else a*b/mp.sqrt(a*a+b*b)
    initial = (R(2), b) if start == "up" else (2-offset, offset)

    def oracle(x, tiny):
        X, Y = x
        u, v = (X-2)/a, Y/b
        assert (max(abs(u), abs(v)) if square else u*u+v*v) <= 1+tiny
        # f=(||x||^2+4)/4 - (|Y| + X*(pi-theta))/pi, target (2,0).
        p = mp.pi - mp.atan2(abs(Y), X)
        r2 = X*X + Y*Y
        c = R(".5") - abs(Y)/(mp.pi*r2)
        g = c*X-p/mp.pi, c*Y
        value = (r2+4)/4 - (abs(Y)+X*p)/mp.pi
        if square and any(g):
            s = 2+(-a if g[0] >= 0 else a), -b if g[1] >= 0 else b
        else:
            s = ellipse(g, a, b)
        return g, s, value

    L0, gamma = (R(".5"), R(1)) if name in ("D05", "D125") else (R("1.01"), R(".7"))
    return Case(("ReLU", name, start), initial, oracle, L0, R(1), gamma)


def cases():
    for name in ("disk", "right", "ellipse", "square", "left", "shifted"):
        for j in range(1, 4 if name in ("square", "left") else 3):
            yield power(name, j)
    for name in ("D05", "D125", "D18", "ellipse", "square"):
        for start in ("up", "diag"):
            yield relu(name, start)


def restart(history, initial, end, tiny):
    # Reverse product weights, independently checked by removing the initial mass.
    weights, residual = [], R(1)
    for s, alpha in reversed(history):
        weights.append((s, residual*alpha))
        residual *= 1-alpha
    total = mp.fsum(w for _, w in weights)
    assert abs(total+residual-1) < tiny
    if all(s == weights[0][0] for s, _ in weights):
        y = weights[0][0]  # Preserve an exact zero gap at a repeated vertex.
    else:
        y = tuple(mp.fsum(s[j]*w for s, w in weights)/total for j in (0, 1))
    direct = tuple((v-residual*u)/(1-residual) for u, v in zip(initial, end))
    assert max(map(abs, diff(y, direct))) < tiny
    return y


def count(case, method, width):
    calls = 0
    target, tiny = case.gamma/10000, R("1e-45")
    e = mp.exp(1)

    def query(x):
        nonlocal calls
        calls += 1
        assert calls <= 300001
        g, s, h = case.oracle(x, tiny)
        G = dot(g, diff(x, s))
        assert -tiny <= h <= G/case.gamma + tiny and G >= -tiny
        return State(x, g, s, max(R(0), G), e*(case.L0+case.L1*mp.sqrt(dot(g, g))))

    def advance(u):
        d = diff(u.s, u.x)
        a = min(R(1), u.gap/(u.M*dot(d, d)))
        return query(u.s if a == 1 else tuple(x+a*t for x, t in zip(u.x, d))), a

    def trial(old, raw, v):
        # Continue a trial for another block only if its own gap halved.
        while v.gap > raw.gap:
            goal = max(raw.gap, v.gap/2)
            for _ in range(width):
                v, _ = advance(v)
                if v.gap <= goal:
                    break
            else:
                return raw
        def model(x):
            d = diff(x, old.x)
            return dot(old.g, d) + old.M*dot(d, d)/2
        d = diff(v.x, old.x)
        if v.gap == 0 or (case.L1**2*dot(d, d) <= 1 and model(v.x) <= model(raw.x)):
            return v
        return raw

    u = query(case.start)
    if method == "FW":
        while u.gap > target:
            u, _ = advance(u)
        return calls
    while u.gap > target:
        initial, goal, history = u.x, u.gap/2, []
        for i in range(width):
            old = u
            u, a = advance(old)
            history.append((old.s, a))
            if u.gap <= goal or (u.gap <= target and (method == "HALVE" or i+1 < width)):
                break
        else:
            if all(a < 1 for _, a in history):
                v = query(restart(history, initial, u.x, tiny))
                u = v if method == "HALVE" else trial(old, u, v)
            width *= 2
    return calls


def main():
    columns = [m + (str(w) if w else "") for m, w in METHODS]
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == ["task", "set", "start", *columns]
        data = list(rows)
    reference = {(row["task"], row["set"], row["start"]): row for row in data}
    problems = list(cases())
    assert len(reference) == len(data) == len(problems) == 24
    assert {problem.key for problem in problems} == set(reference)
    errors = 0
    for problem in problems:
        for column, (method, width) in zip(columns, METHODS):
            actual = count(problem, method, width)
            expected = int(reference[problem.key][column])
            if actual != expected:
                print("Mismatch", *problem.key, column, "CSV", expected, "mp", actual, flush=True)
                errors += 1
    print("mp.dps", mp.dps, "cases", len(problems), "counts", len(problems)*len(columns),
          "mismatches", errors)
    assert not errors


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    with mp.workdps(60):
        main()
