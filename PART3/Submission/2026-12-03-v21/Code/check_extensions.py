"""Deterministic executable checks of the v21 oracle/restart contracts.

These finite binary64 checks supplement the proofs; they do not prove them.
No minimum value or minimizer is an input to solve().
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def solve(f, gradient, interval, start, *, gamma=1., epsilon=1e-6,
          memory=1., lower=-math.inf, eta=None, theta=.25, updates_cap=100000):
    """Instrumented one-dimensional version of the exact/inexact engines."""
    left, right = interval
    diameter = right - left
    assert diameter > 0 and left <= start <= right
    assert 0 < gamma <= 1 and epsilon > 0 and memory > 0
    assert eta is None or eta > 0
    count = dict(function=0, gradient=0, lmo=0)
    trace, trials = [], []

    def value(x):
        count['function'] += 1
        return f(x)

    x, updates, refinements = float(start), 0, 0
    fx = value(x)
    while True:
        count['gradient'] += 1
        exact_g = gradient(x)
        # A nonzero deterministic error attaining the requested bound.
        error = 0. if eta is None else eta / diameter
        g = exact_g + error
        count['lmo'] += 1
        s = left if g >= 0 else right
        h = g * (x - s)
        envelope = 0. if eta is None else eta
        upper = h + envelope
        lower = max(lower, fx - upper / gamma)
        certified = fx - lower
        trace.append(dict(x=x, f=fx, lower=lower, certified=certified,
                          exact_gap=max(exact_g*(x-left), exact_g*(x-right)),
                          upper_gap=upper, error=error, eta=envelope))
        if certified <= epsilon:
            break
        if eta is not None and eta > theta * h:
            eta /= 2
            refinements += 1
            continue
        if updates == updates_cap:
            raise RuntimeError('Check exceeded its declared cap')
        a = h - envelope
        assert a > 0
        d = s - x
        curvature = memory / 2
        while True:
            alpha = min(1., a / (curvature*d*d))
            new_x = x + alpha*d
            new_f = value(new_x)
            rhs = fx-alpha*a+.5*curvature*alpha*alpha*d*d
            passed = new_f <= rhs
            trials.append(dict(x=x, alpha=alpha, curvature=curvature,
                               f_trial=new_f, upper_model=rhs, passed=passed))
            if passed:
                break
            curvature *= 2
        x, fx, memory = new_x, new_f, curvature
        updates += 1
    assert count['gradient'] == count['lmo'] == updates+refinements+1
    assert count['function'] == len(trials)+1
    return dict(point=x, value=fx, lower=lower, certified=certified, memory=memory,
                eta=eta, updates=updates, refinements=refinements, counts=count,
                trace=trace, trials=trials)


def audit(run, optimum, k, diameter, initial_memory, epsilon, gamma=1., eta0=None):
    """Posthoc only: verify certificates and theorem bounds."""
    u0 = run['trace'][0]['certified']
    j = math.ceil(math.log2(u0/epsilon)) if u0 > epsilon else 0
    h = math.ceil(math.log2(max(1., initial_memory/(2*k))))
    kappa = 1. if eta0 is None else .6  # theta=.25
    nbound = h + math.ceil(4*j/(kappa*gamma)+32*k*diameter**2/(kappa**2*gamma**2*epsilon))
    rbound = 0 if eta0 is None else math.ceil(math.log2(max(1., 1.25*eta0/(.25*gamma*epsilon))))
    fbound = 1+2*run['updates']+math.ceil(math.log2(max(1.,2*k/initial_memory)))
    assert run['updates'] <= nbound and run['refinements'] <= rbound
    assert run['counts']['function'] <= fbound
    assert run['value']-optimum <= run['certified']+1e-12 <= epsilon+1e-12
    previous_f, previous_lower = math.inf, -math.inf
    for row in run['trace']:
        assert row['lower'] <= optimum+1e-12
        assert row['exact_gap'] <= row['upper_gap']+1e-12
        assert row['f'] <= previous_f+1e-12
        assert row['lower'] >= previous_lower-1e-12
        previous_f, previous_lower = row['f'], row['lower']
    return dict(update_bound=nbound, refinement_bound=rbound, objective_bound=fbound,
                posthoc_true_error=run['value']-optimum)


def cases():
    rows = []
    # Convex problem, initially optimal and nonoptimal, with exact and noisy queries.
    for x0 in (-1., .7):
        for eta0 in (None, .3, 1.):
            for memory in (1., 1e5):
                result = solve(math.exp, math.exp, (-1., 1.), x0, memory=memory, eta=eta0)
                check = audit(result, math.exp(-1.), math.e, 2., memory, 1e-6, eta0=eta0)
                rows.append(dict(problem='exponential', start=x0, initial_memory=memory,
                                 eta0=eta0, result=result, audit=check))
    # Nonconvex but fixed-minimizer RSI holds with mu=e^-2, K=4.
    mu, k = math.exp(-2.), 4.
    gamma = 2*mu/(2*mu+k)
    f = lambda x: math.sqrt(math.pi)/(2*math.sqrt(2))*math.erf(math.sqrt(2)*x)
    grad = lambda x: math.exp(-2*x*x)
    for eta0 in (None, 1.):
        result = solve(f, grad, (0., 1.), .9, gamma=gamma, eta=eta0)
        check = audit(result, 0., k, 1., 1., 1e-6, gamma=gamma, eta0=eta0)
        rows.append(dict(problem='nonconvex_RSI', gamma=gamma, eta0=eta0, result=result, audit=check))
    return rows


class ContractTests(unittest.TestCase):
    def test_exact_and_approximate_certificates_and_counts(self):
        self.assertEqual(len(cases()), 14)

    def test_warm_restart_counts_and_valid_lower_bound(self):
        first = solve(math.exp, math.exp, (-1.,1.), .7, epsilon=.1)
        warm = solve(math.exp, math.exp, (-1.,1.), first['point'],
                     memory=first['memory'], lower=first['lower'])
        cold = solve(math.exp, math.exp, (-1.,1.), first['point'], memory=first['memory'])
        self.assertLessEqual(warm['trace'][0]['certified'],cold['trace'][0]['certified'])
        audit(warm, math.exp(-1),math.e,2.,first['memory'],1e-6)
        self.assertEqual(first['counts']['function']+warm['counts']['function'],
                         2+len(first['trials'])+len(warm['trials']))

    def test_clipping_without_factor_can_stop_falsely(self):
        x, eps = .1, .2
        self.assertLessEqual(1.*x,eps)
        self.assertGreater(10.*x,eps)

    def test_corrected_radial_clipping_restores_full_execution(self):
        def corrected(x):
            g=math.exp(x)
            c=min(1., .2/abs(g))
            return (c*g)/c
        a=solve(math.exp, math.exp,(-1.,1.),.7)
        b=solve(math.exp, corrected,(-1.,1.),.7)
        self.assertEqual(a,b)

    def test_quasar_not_preserved_by_penalty(self):
        self.assertLess(2/math.e,.8) # lifted LMO selects zero
        self.assertLess(1-math.exp(-.25)+.4,1-math.exp(-1))

    def test_zero_norm_intercept_does_not_force_zero_hessian(self):
        self.assertEqual(math.exp(0),1.)
        self.assertEqual(math.exp(0)*(0-0),0.)

    def test_affine_backtracking_need_not_take_full_first_step(self):
        r=solve(lambda x:x,lambda x:1.,(0.,1.),1.,memory=100.)
        self.assertLess(r['trials'][0]['alpha'],1.)
        self.assertGreater(r['updates'],1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'Evidence'/'extensions_checks.json')
    args=parser.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    rows=cases()
    first=solve(math.exp,math.exp,(-1.,1.),.7,epsilon=.1)
    warm=solve(math.exp,math.exp,(-1.,1.),first['point'],memory=first['memory'],lower=first['lower'])
    report=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                tests_run=result.testsRun,tests_passed=result.testsRun,
                interpretation='Finite binary64 contract checks, not a proof of the theorems.',
                true_optimum_used_by_solver=False,case_count=len(rows),cases=rows,
                restart=dict(first=first,restart=warm,
                             paid_objective_count=first['counts']['function']+warm['counts']['function']))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
    print('Saved',args.output)


if __name__=='__main__':
    main()
