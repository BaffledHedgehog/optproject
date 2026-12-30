"""Interval certificate of two covering branches. Place next to two_returns.py."""
from fractions import Fraction as Q
from two_returns import Box, CENTER, RADIUS, WORDS, V, LEN2, dot

TRANSVERSE = Q("0.022")
SEPARATION = Q("0.0002")


def matrix(word):
    # C^{-1} L_last ... L_first C, where C = [[1,1],[1,-1]].
    a, b, d = [Box(c-RADIUS, c+RADIUS) for c in CENTER[:3]]
    columns = []
    for sign in (1, -1):
        col = Box(1), Box(sign)
        for letter in word:
            i = int(letter)
            v = V[i]
            Kv = (a*v[0]+b*v[1], b*v[0]+d*v[1])
            r = dot(col, v)/LEN2[i]
            col = tuple(x-r*h for x,h in zip(col,Kv))
        columns.append(((col[0]+col[1])/2, (col[0]-col[1])/2))
    return list(zip(*columns))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that inequalities are checked")
    assert WORDS == ("012101001", "102100110")
    R, h = TRANSVERSE, SEPARATION
    advertised = ((-241, 764), (-308, 696))
    for word, left, right, (u,v) in zip(WORDS, (h, -R), (R, -h), advertised):
        (a,b), (c,d) = matrix(word)
        print(word)
        print("  a",a,"b",b)
        print("  c",c,"d",d)
        amp = a+b*Box(-R,R)
        assert Q("0.100") < amp.lo <= amp.hi < Q("0.103")
        slope = (a*d-b*c)/(amp*amp)
        assert Q("4.58") < slope.lo <= slope.hi < Q("4.66")
        print("  amplitude on [-R,R]",amp,"angular derivative",slope)
        lo = (c+d*left)/(a+b*left)
        hi = (c+d*right)/(a+b*right)
        print("  left endpoint",left,"image",lo)
        print("  right endpoint",right,"image",hi)
        assert Q(u,10000) < lo.lo <= lo.hi < Q(u+1,10000) < -R
        assert R < Q(v,10000) < hi.lo <= hi.hi < Q(v+1,10000)
    print("Both intervals strictly cover [-0.022,0.022].")


if __name__ == "__main__":
    main()
