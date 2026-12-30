"""Re-run the original section 3 examples and compare the restart variants.

Run in a checkout with the accompanying experiments/ and results/ folders.
All counts include the first gradient and LMO. Standard library only.
"""
import csv
from math import e, fsum, hypot, sqrt
from pathlib import Path
import sys
import halving
import probe

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments'))
import relu


def base(x, grad, lmo, l0, l1, gamma, tol):
    for n in range(1, 100002):
        g = grad(x)
        s = lmo(g)
        d = (s[0]-x[0], s[1]-x[1])
        G = -fsum(a*b for a, b in zip(d, g))
        assert G >= -1e-14
        if G <= tol*gamma:
            return n
        M = e * (l0+l1*hypot(*g))
        step = min(1., G/(M*fsum(a*a for a in d)))
        x = tuple((1-step)*u + step*v for u,v in zip(x,s))
    raise RuntimeError("The reference run did not terminate")


def test(task, domain, start, x0, grad, lmo, l0, l1, gamma, expected, feasible, tol=1e-4):
    def checked(x):
        assert feasible(x)
        return grad(x)
    args = (x0, checked, lmo, l0, l1, gamma, tol)
    original = base(*args)
    assert original == expected + 1, (domain, start, original, expected)
    row = [task, domain, start, original]
    for width in (1, 8, 32):
        for solver in (halving.solve, probe.probe):
            run = solver(*args, m_init=width)
            assert run.terminated
            best = run.x if solver is halving.solve else run.best
            g = checked(best)
            assert fsum(a*(b-c) for a,b,c in zip(g,best,lmo(g))) <= tol*gamma
            row.append(run.queries)
    return row


def cuts():
    with (ROOT / 'results/cuts.csv').open(encoding='utf-8') as f:
        ref = {(r['set'], int(r['start'])):int(r['N_G']) for r in csv.DictReader(f)
               if r['rule']=='vs' and float(r['tol'])==1e-4}
    for (name, j), expected in ref.items():
        # Coordinates relative to the minimizer (b, h), as in cuts.py.
        b = 1.25 if name=='left' else 1.
        h = float(name=='shifted')
        w = .5 if name=='ellipse' else 1.
        x0 = ((2-b, .4+h), (2.6-b, -.25+h), (0., .25))[j-1]

        def grad(x):
            X,Y = x[0]+b, x[1]+h
            r = hypot(X,Y)
            c = 1/(2*r*sqrt(r))
            return c*X, c*Y

        def feasible(x):
            X,Y = b+x[0], h+x[1]
            if name in ('square','shifted'):
                return (1-1e-12 <= X <= 3+1e-12 and
                        abs(Y-2*h) <= 1+1e-12)
            return (hypot(X-2,Y/w) <= 1+1e-12 and
                    (name!='right' or X <= 2.7+1e-12) and
                    (name!='left' or X >= 1.25-1e-12))

        def lmo(g):
            X,Y = g
            if name=='shifted':
                assert X>0 and Y>0
                return 0., 0.
            if name=='square':
                assert X>0
                return 0., -1. if Y>=0 else 1.
            norm = hypot(X,w*Y)
            assert X>0
            if name=='left' and 2-X/norm < b:
                v = sqrt(7)/4
                return 0., -v if Y>=0 else v
            # 2-X/norm-b in a form that also works near the leftmost point.
            return (1-b) + (w*Y)**2/(norm*(norm+X)), -w*w*Y/norm

        yield test('power',name,j,x0,grad,lmo,.5,1.5,.75,expected,feasible)


def regression():
    with (ROOT / 'results/relu_hits.csv').open(encoding='utf-8') as f:
        ref = {(r['set'], r['start']):int(r['N_gap']) for r in csv.DictReader(f)
               if r['rule']=='VS' and float(r['tolerance'])==1e-4}
    for name,a,b,_,l0,gamma in relu.SETS:
        def feasible(x):
            return (max(abs(x[0]/a),abs(x[1]/b)) if name=='square'
                    else hypot(x[0]/a,x[1]/b)) <= 1+1e-12

        def lmo(g):
            if g==(0.,0.):
                return -a,0.
            return relu.vertex(name,a,b,*g)

        tau = b if name=='square' else a*b/hypot(a,b)
        for start,x0 in (('up',(0.,b)),('diag',(-tau,tau))):
            yield test('ReLU',name,start,x0,lambda x: relu.model(x)[1:],lmo,
                       l0,1.,gamma,ref[name,start],feasible)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O.')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['task','set','start','FW','HALVE1','PROBE1','HALVE8','PROBE8','HALVE32','PROBE32'])
    rows = [*cuts(), *regression()]
    assert len(rows)==24
    out.writerows(rows)
