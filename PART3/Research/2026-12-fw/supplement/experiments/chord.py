"""Step (5) with f=sqrt(norm(X)), computed in z=x_1-b to avoid cancellation.

Calls use the extreme response (b,-v) for y=0. Iterations count transitions.
No dependencies outside Python's standard library. Run with --full for 1e-6.
"""
from math import e, sqrt, hypot, copysign
from sys import argv

def verify(name, b, v, x0, y0, goals, expected=()):
    gamma = 0.75
    A = 0.5/sqrt(b)
    c = A/b
    M = e*(0.5+1.5*A)
    print(f"{name}, X0=({x0:g}, {y0:g}), b={b:g}, v={v:.12g}")
    print(f"limits kh={(M-c/2)*v*v:.10g}, kG={M*v*v:.10g}, eps*N={M*v*v/gamma:.10g}, w={A/(v*(2*M-c)):.10g}, chord-factor={1-c/M:.10g}")
    z, y, k = x0-b, y0, 0
    assert z >= 0
    if name == "disk":
        assert (x0-2)**2+y0*y0 <= 1
    else:
        assert x0 <= 3 and abs(y0) <= v
    for i, tol in enumerate(goals):
        while True:
            x = b+z
            t = hypot(x,y)
            troot = sqrt(t)
            scalar = 0.5/(t*troot)
            gap = scalar*(x*z + abs(y)*(abs(y)+v))
            mul = e*(0.5+0.75/troot)
            step = gap/(mul*(z*z+(abs(y)+v)**2))
            if gap <= gamma*tol:
                h=(z*(2*b+z)+y*y)/((t+b)*(troot+sqrt(b)))
                w = abs(y)/z if z else 0
                print(f"eps={tol:g}  N={k:>9}  eps*N={tol*k:.10f}  kh={k*h:.9f}  kG={k*gap:.9f}  k*alpha={k*step:.9f}  w={w:.9f}")
                if i < len(expected): assert k == expected[i], (k,expected[i])
                break
            assert 0 < step < 1 and k < 10**8
            y -= step*(y+copysign(v,y))
            z *= 1-step
            k += 1
    print()

if __name__ == "__main__":
    v = sqrt(7)/4
    goals = [1e-3,1e-4,1e-5]+([1e-6] if "--full" in argv else [])
    verify("disk",1.25, v,1.25,.25,[1e-4,1e-6,1e-8],(57,95,134))
    verify("disk",1.25, v,2,.4,goals)
    verify("disk",1.25, v,2.6,-.25,goals)
    verify("square",1,1,2,.4,goals)
