"""Independent numerical implementation checks; these are not theorem proofs."""
import unittest
import numpy as np
from scipy.optimize import linprog
from benchmark_l1 import (PoissonL1Lift, InvocationCounter, checked_solve,
                          audit_lift_trace, reference_interval, METHODS, make_data)


class LiftTests(unittest.TestCase):
    def setUp(self):
        A, y = make_data(4, 11)
        self.p = PoissonL1Lift(A, y, 1.0, 0.1)

    def test_exact_lmo_against_linear_program(self):
        p = self.p
        n = p.original_n
        rng = np.random.default_rng(907)
        coefficients = list(rng.normal(size=(100, p.n)))
        coefficients += [np.zeros(p.n), np.array([1., -1., 0, 0, 1]), np.array([1., -1., 0, 0, 0]), np.array([0., 0, 0, 0, -1.])]
        C = np.zeros((2*n+1, 2*n+1))
        C[:n, :n] = np.eye(n); C[n:2*n, :n] = -np.eye(n)
        C[:n, n+1:] = C[n:2*n, n+1:] = -np.eye(n)
        C[-1, n] = -1; C[-1, n+1:] = 1
        for c in coefficients:
            lp = linprog(np.r_[c, np.zeros(n)], A_ub=C, b_ub=np.zeros(2*n+1),
                         bounds=[(None, None)]*n+[(0, p.radius)]+[(0, None)]*n, method="highs")
            self.assertTrue(lp.success)
            s = p.lmo(c)
            self.assertTrue(p.feasible(s))
            self.assertAlmostEqual(float(c@s), lp.fun, places=10)
        np.testing.assert_array_equal(p.lmo(np.array([1., -1., 0, 0, 0])), [-1, 0, 0, 0, 1])
        np.testing.assert_array_equal(p.lmo(np.array([1., -1., 0, 0, 1])), np.zeros(5))

    def test_derivatives(self):
        p = self.p
        z = np.array([0.1, -0.15, 0.05, 0, 0.8])
        h = 1e-5
        eye = np.eye(p.n)
        fdg = np.array([(p.objective(z+h*v)-p.objective(z-h*v))/(2*h) for v in eye])
        fdh = np.column_stack([(p.gradient(z+h*v)-p.gradient(z-h*v))/(2*h) for v in eye])
        np.testing.assert_allclose(p.gradient(z), fdg, atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(p.hessian(z), fdh, atol=1e-10, rtol=1e-8)

    def test_penalty_equivalence(self):
        p = self.p
        rng = np.random.default_rng(817)
        for _ in range(50):
            x = rng.normal(size=p.original_n)
            x *= rng.uniform(0, p.radius)/np.linalg.norm(x, 1)
            norm = np.linalg.norm(x, 1)
            a = p.A@x
            penalized = np.mean(np.exp(a)-p.y*a)+p.tau*norm
            self.assertAlmostEqual(p.objective(np.r_[x, norm]), penalized)
            self.assertGreaterEqual(p.objective(np.r_[x, p.radius])+1e-12, penalized)

    def test_actual_counter_invocation(self):
        c = InvocationCounter(self.p)
        z = np.zeros(self.p.n)
        c.objective(z); c.objective(z); g = c.gradient(z); c.lmo(g)
        self.assertEqual(c.actual, {"f_calls": 2, "g_calls": 1, "lmo_calls": 1})
        for method in METHODS:
            result, _, _ = checked_solve(self.p, z, method, 1e-4, 8)
            self.assertGreater(result["f_calls"], 1)

    def test_initial_optimum(self):
        p = PoissonL1Lift(np.eye(3), np.ones(3), 1.0, 0.1)
        for method in METHODS:
            result, trace, _ = checked_solve(p, np.zeros(4), method, 1e-4, 20)
            self.assertEqual(result["status"], "converged")
            self.assertEqual(result["attempts"], 0)
            self.assertEqual(len(trace), 1)
            self.assertEqual([result[k] for k in ("f_calls", "g_calls", "lmo_calls")], [1, 1, 1])

    def test_feasibility_certificates_conditional_descent(self):
        p = self.p
        ref = reference_interval(p)
        for method in METHODS:
            for start in [np.zeros(p.n), np.array([1., 0, 0, 0, 1])]:
                result, trace, _ = checked_solve(p, start, method, 1e-4, 100)
                self.assertTrue(audit_lift_trace(p, method, result, trace, ref, 1e-4)["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
