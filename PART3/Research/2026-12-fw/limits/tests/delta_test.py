"""Numerical check of FW on Delta_5, in the original five coordinates.

Python 3, standard library. Run python delta_test.py [--steps 50000].
A periodic suffix is an observation over the finite run. The proof of
eventual periodicity and the limits is separate from this check.
Each pair u/v reports observed/predicted, never their quotient. "from" is
the first choice of 0 on the longest strictly periodic suffix of the run.
For scores the last observation is the last choice of 0. Over the final
257 states the rate column checks kz, kh, kG, k alpha and k lambda. The
score column checks the mean shift, the sorted centered scores divided
by z^2 and the first two rare-vertex cost margins divided by z^3.
Errors are relative to the predicted scale, including 2da for all three
centered scores. Ties are resolved by the smallest coordinate index.
"""
import argparse
from decimal import Decimal as D, getcontext

getcontext().prec = 60
E = D(1).exp()
PI = D(1)/2, D(1)/6, D(1)/6, D(1)/6, D(0)
# name, start in hundredths, L0, L1
CASES = (
    ('vertex',  (0, 0, 0, 0, 100), '1', '0.01'),
    ('uniform', (20, 20, 20, 20, 20), '1', '0.01'),
    ('skew',    (8, 11, 52, 6, 23), '1', '0.01'),
    ('near',    (89, 1, 1, 8, 1), '1', '0'),
    ('mixed',   (12, 35, 3, 44, 6), '1', '1'),
)


def run(steps, name, start, l0, l1):
    x = [D(t)/100 for t in start]
    l0,l1 = D(l0),D(l1)
    M = E*(l0+l1)
    d = 1/(2*M-1)
    rho = 1-1/M
    a = (D(5)/4+3*d*d-2*d*E*l1)/(M*(1+rho))
    kz,kg = (2*M-1)/3, 2*M/3
    target = 2*d*a
    indices = bytearray()
    last_bad = -1
    errors = [D(0)]*8
    tail = steps - 256
    rare_order = None
    for k in range(steps+1):
        z = x[4]
        w = [t-v for t,v in zip(x,PI)]
        g = w[:]
        g[4] += 1
        order = sorted(range(5),key=g.__getitem__)  # ties by first index
        i = order[0]
        margin = g[order[1]]-g[i]
        if not margin:
            last_bad = k
        if k>=8 and i!=indices[k-8]:
            last_bad = max(last_bad,k-8)
        indices.append(i)
        norm = sum(t*t for t in g).sqrt()
        direction = [int(j==i)-x[j] for j in range(5)]
        r2 = sum(t*t for t in direction)
        gap = -sum(t*v for t,v in zip(g,direction))
        alpha = min(D(1), gap/(E*(l0+l1*norm)*r2))
        assert i<4 and z>0 and 0<alpha<1
        if k>=tail:
            assert min(x)>=0 and abs(sum(x)-1)<D('1e-50') and margin>0
            h = z+sum(t*t for t in w)/2
            b = D(1)/3 if i==0 else D(1)
            lam = gap/(2*norm*r2)
            tests = [k*z/kz, k*h/kz, k*gap/kg, 3*b*k*alpha/2, 3*b*k*lam/M]
            if i==0:
                # The three normalized scores before selecting vertex 0.
                offset = sum(t*v for t,v in zip(w,PI))
                q = [(w[j]-offset)/z for j in (1,2,3)]
                mean = sum(q)/3
                z0 = z
                rare_order = sorted((1,2,3), key=lambda j:q[j-1])
                xi = sorted((v-mean)/(z*z) for v in q)
                tests.append((mean-d)/(a*z))
                errors[6] = max(errors[6],*(abs(t/target-j) for t,j in zip(xi,(-1,0,1))))
            elif rare_order is not None:
                if len(rare_order)>1:
                    errors[7] = max(errors[7], abs(margin/(z**3*target)-1))
                assert i==rare_order.pop(0)
            for j,t in enumerate(tests):
                errors[j] = max(errors[j],abs(t-1))
        if k<steps:
            x = [t+alpha*v for t,v in zip(x,direction)]

    first = indices.index(0,last_bad+1)
    word = indices[first:first+8]
    assert first<=tail and sorted(word[1:4])==[1,2,3]
    assert word[4]==0 and word[5:]==word[1:4][::-1]
    assert all(t==word[j%8] for j,t in enumerate(indices[first:]))
    # Conservative numerical tolerances for the listed starts, not a rate theorem.
    tol = D('0.03') if steps>=10000 else D('0.30')
    assert max(errors)<tol, errors
    print(f'{name:7} {first:4} {"".join(map(str,word))}  '
          f'{k*z:.7f}/{kz:.7f} {k*gap:.7f}/{kg:.7f} '
          f'{(mean-d)/z0:.7f}/{a:.7f} {xi[2]:.7f}/{target:.7f} '
          f'{max(errors[:5]):.2e} {max(errors[5:]):.2e}')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=50000)
    steps = parser.parse_args().steps
    if steps<1000:
        parser.error('Use at least 1000 steps for the tail tests.')
    print('steps =',steps,'  decimal precision =',getcontext().prec)
    print('case    from 8 letters   kz/limit  kG/limit  (mean-d)/z / a  '
          'xi_max/(2da)  maxerr_rates maxerr_scores')
    for problem in CASES:
        run(steps,*problem)
