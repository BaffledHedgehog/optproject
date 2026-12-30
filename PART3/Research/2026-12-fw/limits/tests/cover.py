"""Finite covering proof for all starts in the two-cycle quadratic example.

Python 3, standard library. Run next to quadratic.py, without -O.
Lists may degenerate to a segment or a point. Intersections retain the
boundary in every incident branch. No floating point input or rounding.
"""
from fractions import Fraction as F
from collections import Counter
from quadratic import PI, WORDS, advance, fixed_point, norm2, axpy


def cut(poly, i, j):
    """Intersect the convex polygon in cyclic order with u_j >= u_i."""
    if not poly:
        return ()
    out = []
    prev = poly[-1]
    a = prev[j] - prev[i]
    for v in poly:
        b = v[j] - v[i]
        if a*b < 0:
            t = a/(a-b)
            p = axpy(prev, t, axpy(v, -1, prev))
            assert 0 < t < 1 and p[j] == p[i]
            out.append(p)
        if b >= 0:
            out.append(v)
        prev, a = v, b
    return tuple(out)


def image(poly, i):
    for j in range(3):
        if j != i:
            poly = cut(poly, i, j)
    # Each T_i is affine and preserves cyclic order on the tangent plane.
    return tuple(advance(v, i)[0] for v in poly)


def core(pi=PI):
    """The triangle pi.u - min(u) <= 1/5 in sum(u)=0."""
    return tuple(tuple((F(int(i == j))-F(1, 3))/(5*pi[j])
                       for i in range(3)) for j in range(3))


def certify():
    q = {w: fixed_point(w)[0] for w in WORDS}
    active = [core()]
    terminals = Counter()
    count = 0
    for step in range(1, 93):
        todo = []
        for poly in active:
            for i in range(3):
                child = image(poly, i)
                if not child:
                    continue
                count += 1
                assert all(sum(v) == 0 for v in child)
                for w, point in q.items():
                    if all(norm2(axpy(v, -1, point)) < F(1, 100)**2 for v in child):
                        terminals[w] += 1
                        break
                else:
                    todo.append(child)
        active = todo
        if step == 1 or step % 10 == 0 or not active:
            print("step", step, "active", len(active), "images", count,
                  "captured", *(terminals[w] for w in WORDS))
        if not active:
            break
    assert not active and step == 92
    assert count == 2463 and [terminals[w] for w in WORDS] == [29, 32]
    print("All limiting paths from the core enter a strict radius-1/100 disk.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    certify()
