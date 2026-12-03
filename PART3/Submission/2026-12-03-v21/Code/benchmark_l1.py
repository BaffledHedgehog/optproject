"""Frozen v21 L1 Poisson benchmark, reusing the unchanged v20 solver.

Run from the release root: python Code/benchmark_l1.py
The lifted objective is smooth; references and audits never enter solve().
"""
from __future__ import annotations

import os
# Set before importing numerical libraries; sequential timing repetitions.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import LinearConstraint, minimize
from fw_baselines_v20 import METHODS, LABELS, solve, make_data, dump, write_csv

PROTOCOL = {
    "model_id": None, "version": "v21-l1", "dimensions": [4, 12],
    "rows_per_dimension": 12, "seeds": [11, 29, 47], "radii": [1.0, 4.0],
    "taus": [0.02, 0.1], "starts": ["zero", "plus_axis"],
    "epsilon": 1e-4, "max_attempts": 20000, "timing_repetitions": 3,
    "methods": list(METHODS), "latent_norm": 1.2,
    "expected_problems": 24, "expected_records": 384,
    "armijo_beta": 0.5, "armijo_sigma": 0.5,
    "backtracking_initial_M": 1.0, "backtracking_eta": 0.5,
    "backtracking_tau": 2.0, "line_bisection_width": 1e-12,
    "ac_delta": 1.0, "gamma": 1.0,
    "domain": "Q_R={(x,t): ||x||_1 <= t <= R}",
    "objective": "mean(exp(Ax)-y*Ax)+tau*t",
    "lmo": "zero if q>=max(abs(p)); otherwise (-R*sign(p_j)*e_j,R), smallest j tie",
    "diameter": "2R in lifted Euclidean norm",
    "gap_constants": "L0=B^2*(1+mean(y^2)/2), L1=B^2",
    "norm_constants": "norm_L0=L0, norm_L1=R*B^2",
    "global_bound": "exp(BR)*||A||_2^2/m",
    "retention": "All initial-optimum and capped cases retained; no tuning/filtering.",
    "declared_results": ["summary.json", "traces.csv.gz"],
    "timing": "3 sequential untraced repetitions per record; median; deterministic work checked against traced run",
    "assertion_tested": "Numerical implementation, feasibility, accounting, conditional descent, sampled Hessian and certificate checks on this finite grid",
    "non_claims": ["Numerical checks do not prove theorems", "Synthetic data do not establish application performance", "Timing repetitions are not independent problem instances"],
}


@dataclass
class PoissonL1Lift:
    A: np.ndarray
    y: np.ndarray
    radius: float
    tau: float

    def __post_init__(self):
        self.m, self.original_n = self.A.shape
        self.n = self.original_n + 1
        assert self.radius > 0 and self.tau >= 0
        self.B = float(np.max(np.linalg.norm(self.A, axis=1)))
        self.L0 = self.B**2 * (1 + float(np.mean(self.y**2)) / 2)
        self.L1 = self.B**2
        self.diameter = 2 * self.radius
        self.norm_L0, self.norm_L1 = self.L0, self.radius * self.B**2
        self.global_L = math.exp(self.B * self.radius) * float(np.linalg.norm(self.A, 2))**2 / self.m

    def objective(self, z):
        a = self.A @ z[:-1]
        return float(np.mean(np.exp(a) - self.y * a) + self.tau * z[-1])

    def gradient(self, z):
        return np.r_[self.A.T @ (np.exp(self.A @ z[:-1]) - self.y) / self.m, self.tau]

    def hessian(self, z):
        result = np.zeros((self.n, self.n))
        result[:-1, :-1] = self.A.T @ (np.exp(self.A @ z[:-1])[:, None] * self.A) / self.m
        return result

    def lmo(self, coefficient):
        p, q = coefficient[:-1], coefficient[-1]
        result = np.zeros(self.n)
        j = int(np.argmax(np.abs(p)))
        if q < abs(p[j]):
            result[j] = -self.radius * np.sign(p[j])
            result[-1] = self.radius
        return result

    def feasible(self, z, tolerance=1e-10):
        return bool(np.linalg.norm(z[:-1], 1) <= z[-1] + tolerance and z[-1] <= self.radius + tolerance)


class InvocationCounter:
    """Independent instrumentation of actual problem-method invocations."""
    def __init__(self, problem):
        self.problem = problem
        self.actual = {"f_calls": 0, "g_calls": 0, "lmo_calls": 0}

    def __getattr__(self, key):
        return getattr(self.problem, key)

    def objective(self, z):
        self.actual["f_calls"] += 1
        return self.problem.objective(z)

    def gradient(self, z):
        self.actual["g_calls"] += 1
        return self.problem.gradient(z)

    def lmo(self, g):
        self.actual["lmo_calls"] += 1
        return self.problem.lmo(g)


def checked_solve(problem, start, method, epsilon, max_attempts, record=True):
    counter = InvocationCounter(problem)
    result, trace, end = solve(counter, start, method, epsilon, max_attempts, record)
    assert all(result[k] == v for k, v in counter.actual.items()), (method, result, counter.actual)
    return result, trace, end


def reference_interval(problem):
    """Auxiliary-variable SLSQP, post-hoc diagnostic only; repaired feasible point."""
    n = problem.original_n
    # Variables (x,t,u), with x_i-u_i<=0, -x_i-u_i<=0, sum(u)-t<=0.
    C = np.zeros((2*n+1, 2*n+1))
    C[:n, :n] = np.eye(n)
    C[n:2*n, :n] = -np.eye(n)
    C[:n, n+1:] = C[n:2*n, n+1:] = -np.eye(n)
    C[-1, n] = -1
    C[-1, n+1:] = 1
    def fun(v):
        return problem.objective(v[:n+1])
    def jac(v):
        return np.r_[problem.gradient(v[:n+1]), np.zeros(n)]
    result = minimize(fun, np.zeros(2*n+1), jac=jac, method="SLSQP",
                      constraints=LinearConstraint(C, -np.inf, 0),
                      bounds=[(None, None)]*n + [(0, problem.radius)] + [(0, None)]*n,
                      options={"ftol": 1e-14, "maxiter": 3000})
    z = result.x[:n+1].copy()
    length = float(np.linalg.norm(z[:-1], 1))
    if length > problem.radius:
        z[:-1] *= problem.radius / length
    z[-1] = min(problem.radius, float(np.linalg.norm(z[:-1], 1)))
    assert problem.feasible(z)
    g = problem.gradient(z)
    gap = max(0.0, float(g @ (z - problem.lmo(g))))
    upper = problem.objective(z)
    return {"upper": upper, "lower": upper-gap, "gap": gap, "z": z.tolist(),
            "slsqp_success": bool(result.success), "slsqp_message": str(result.message),
            "l1_norm": float(np.linalg.norm(z[:-1], 1)), "t": float(z[-1]),
            "active": bool(np.linalg.norm(z[:-1], 1) >= problem.radius*(1-1e-6))}


def audit_lift_trace(problem, method, result, trace, reference, epsilon):
    """Lift-specific audit; deliberately does not call the old ball audit."""
    max_descent = max_model = max_feasibility = 0.0
    assert len(trace) == result["attempts"] + 1
    assert result["attempts"] == result["updates"] + result["rejections"]
    assert result["f_calls"] == 1 + sum(r["trials"] for r in trace)
    assert result["lmo_calls"] == result["updates"] + 1
    expected_g = 1
    running_lower = -math.inf
    for i, row in enumerate(trace):
        z = row["x"]
        violation = max(float(np.linalg.norm(z[:-1], 1)-z[-1]), float(z[-1]-problem.radius), 0.0)
        max_feasibility = max(max_feasibility, violation)
        assert problem.feasible(z)
        g = problem.gradient(z)
        s = problem.lmo(g)
        actual_gap = max(0.0, float(g @ (z-s)))
        assert abs(actual_gap-row["gap"]) <= 1e-10
        assert abs(problem.objective(z)-row["objective"]) <= 1e-10
        running_lower = max(running_lower, row["objective"]-actual_gap)
        assert abs(running_lower-row["lower"]) <= 1e-10
        assert abs(row["certificate"]-(row["objective"]-running_lower)) <= 1e-10
        assert row["lower"] <= reference["upper"] + 1e-9
        assert row["objective"] >= reference["lower"] - 1e-9
        assert row["attempt"] == i
        if i == len(trace)-1:
            continue
        nxt = trace[i+1]
        alpha = row["alpha"]
        assert 0 <= alpha <= 1
        trial = (1-alpha)*z + alpha*s
        assert problem.feasible(trial)
        assert abs(problem.objective(trial)-row["trial_objective"]) <= 1e-10
        expected = trial if row["accepted"] else z
        assert np.array_equal(nxt["x"], expected)
        assert nxt["updates"] == row["updates"] + int(row["accepted"])
        assert nxt["rejections"] == row["rejections"] + int(not row["accepted"])
        if method == "line_bisection":
            expected_g += 42 if float(problem.gradient(s) @ (s-z)) > 0 else 1
        elif row["accepted"]:
            expected_g += 1
        assert nxt["g_calls"] == expected_g
        if method != "open_loop" and not row["initialization"]:
            assert nxt["certificate"] <= row["certificate"] + 1e-10
        if method in ("gap_log", "global_L", "norm_smooth", "armijo", "backtracking"):
            residual = nxt["objective"]-row["objective"] + alpha*row["gap"]/2
            max_descent = max(max_descent, residual)
            assert residual <= 1e-10, (method, residual)
    assert expected_g == result["g_calls"]
    for i in np.unique(np.linspace(0, len(trace)-1, min(25, len(trace)), dtype=int)):
        row = trace[i]
        hnorm = float(np.linalg.eigvalsh(problem.hessian(row["x"]))[-1])
        violation = hnorm-problem.L0-problem.L1*row["gap"]
        max_model = max(max_model, violation)
        assert violation <= 1e-10
        assert hnorm <= problem.norm_L0+problem.norm_L1*row["gradient_norm"]+1e-10
        assert hnorm <= problem.global_L+1e-10
    assert (result["status"] == "converged") == (result["certificate"] <= epsilon)
    return {"points": len(trace), "max_descent_violation": max_descent,
            "max_sampled_model_violation": max_model, "max_feasibility_violation": max_feasibility,
            "actual_invocations_checked": True, "passed": True}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "Evidence/l1")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(PROTOCOL)
    if args.smoke:
        protocol.update(dimensions=[4], seeds=[11], radii=[1.0], taus=[0.1], starts=["zero"], timing_repetitions=1, expected_problems=1, expected_records=8)
    # Freeze this on disk before any optimization or reference computation.
    dump(output / "protocol.json", protocol)
    started = datetime.now(timezone.utc).isoformat()
    tic = perf_counter()
    input_paths = [Path(__file__).resolve(), root/"Code/fw_baselines_v20.py", root/"Code/test_l1.py", output/"protocol.json"]
    inputs = [{"path": p.relative_to(root).as_posix(), "sha256": sha(p)} for p in input_paths]
    def git(*argv):
        return subprocess.check_output(["git", *argv], cwd=root, text=True).strip()
    environment = {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "numpy": np.__version__, "scipy": scipy.__version__, "cpu_count": os.cpu_count(),
        "blas_threads": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "repository_commit": git("rev-parse", "HEAD"), "repository_dirty": bool(git("status", "--porcelain")),
        "argv": sys.argv, "timing_note": protocol["timing"]}
    dump(output/"environment.json", environment)
    summaries, audits, references, metadata = [], [], {}, []
    with gzip.open(output/"traces.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = None
        for n in protocol["dimensions"]:
            for seed in protocol["seeds"]:
                A, y = make_data(n, seed)
                for radius in protocol["radii"]:
                    for tau in protocol["taus"]:
                        p = PoissonL1Lift(A, y, radius, tau)
                        pid = f"l1_n{n}_s{seed}_R{radius:g}_tau{tau:g}"
                        dump(output/"data"/(pid+".json"), {"A": A.tolist(), "y": y.tolist(), "radius": radius, "tau": tau})
                        ref = reference_interval(p)
                        references[pid] = ref
                        metadata.append({"problem": pid, "n": n, "lifted_n": p.n, "m": p.m, "seed": seed,
                            "radius": radius, "tau": tau, "B": p.B, "L0": p.L0, "L1": p.L1,
                            "diameter": p.diameter, "global_L": p.global_L, "norm_L0": p.norm_L0, "norm_L1": p.norm_L1,
                            "reference_active": ref["active"]})
                        for start_name in protocol["starts"]:
                            start = np.zeros(p.n)
                            if start_name == "plus_axis":
                                start[0] = start[-1] = radius
                            for method in METHODS:
                                result, trace, end = checked_solve(p, start, method, protocol["epsilon"], protocol["max_attempts"])
                                audit = audit_lift_trace(p, method, result, trace, ref, protocol["epsilon"])
                                times = []
                                for _ in range(protocol["timing_repetitions"]):
                                    repeat, _, other_end = checked_solve(p, start, method, protocol["epsilon"], protocol["max_attempts"], record=False)
                                    assert all(repeat[k] == result[k] for k in result if k != "seconds")
                                    assert np.array_equal(end, other_end)
                                    times.append(repeat["seconds"])
                                result["seconds"] = float(np.median(times))
                                result.update(problem=pid, n=n, lifted_n=p.n, m=p.m, radius=radius, tau=tau, seed=seed, start=start_name,
                                    timing_seconds=times, reference_active=ref["active"],
                                    initial_optimum=bool(trace[0]["certificate"] <= protocol["epsilon"]),
                                    error_lower=max(0.0, result["objective"]-ref["upper"]),
                                    error_upper=max(0.0, result["objective"]-ref["lower"]),
                                    final_l1_norm=float(np.linalg.norm(end[:-1], 1)), final_t=float(end[-1]))
                                summaries.append(result)
                                audits.append({"problem": pid, "start": start_name, "method": method, **audit})
                                for row in trace:
                                    record = {"problem": pid, "start": start_name, "method": method, **row}
                                    record["x"] = json.dumps(row["x"].tolist(), separators=(",", ":"))
                                    record["l1_norm"] = float(np.linalg.norm(row["x"][:-1], 1))
                                    record["t"] = float(row["x"][-1])
                                    if writer is None:
                                        writer = csv.DictWriter(handle, fieldnames=list(record)); writer.writeheader()
                                    writer.writerow(record)
                                dump(output/"summary.json", summaries)
                        print(pid, "completed; reference gap", f"{ref['gap']:.3g}", flush=True)
    assert len(summaries) == protocol["expected_records"]
    assert len(metadata) == protocol["expected_problems"]
    write_csv(output/"summary.csv", summaries)
    dump(output/"audit.json", audits)
    dump(output/"references.json", references)
    dump(output/"problems.json", metadata)
    dump(output/"data_hashes.json", {p.name: sha(p) for p in sorted((output/"data").glob("*.json"))})
    aggregates = []
    for method, label in zip(METHODS, LABELS):
        rows = [r for r in summaries if r["method"] == method]
        aggregates.append({"method": method, "label": label, "records": len(rows),
            "converged": sum(r["status"] == "converged" for r in rows),
            "capped": sum(r["status"] != "converged" for r in rows),
            "initial_optima": sum(r["initial_optimum"] for r in rows),
            **{"median_"+k: float(np.median([r[k] for r in rows])) for k in ("attempts", "updates", "f_calls", "g_calls", "lmo_calls", "seconds", "certificate")}})
    write_csv(output/"aggregate.csv", aggregates)
    dump(output/"aggregate.json", aggregates)
    for record, path in zip(inputs, input_paths):
        record["sha256_after"] = sha(path)
        assert record["sha256"] == record["sha256_after"]
    manifest = {"schema_version": 2, "model_id": None, "claim_id": "v21-l1-finite-benchmark",
        "repository": {"commit": environment["repository_commit"], "dirty": environment["repository_dirty"]},
        "command": [sys.executable, *sys.argv],
        "environment": {"software": [{"name": "Python", "version": platform.python_version()}, {"name": "NumPy", "version": np.__version__}, {"name": "SciPy", "version": scipy.__version__}], "hardware": platform.platform()+"; "+platform.processor()},
        "mathematics": {"assertion_tested": protocol["assertion_tested"], "coefficient_domain": "IEEE float64", "conventions": protocol["domain"]+"; "+protocol["objective"], "inputs": [r["path"] for r in inputs], "bounds": protocol, "non_claims": protocol["non_claims"]},
        "randomness": {"used": True, "generator": "numpy.random.default_rng / PCG64", "seed": protocol["seeds"]},
        "run": {"started_at": started, "runtime_seconds": perf_counter()-tic, "exit_status": 0, "status": "completed", "resource_limits": {"memory_bytes": None, "cpu_seconds": None, "max_cores": 1, "max_threads": 1}},
        "outputs": [{"path": p.relative_to(root).as_posix(), "sha256": sha(p), "kind": "result" if p.parent == output and p.name in protocol["declared_results"] else "log"} for p in sorted(output.rglob("*")) if p.is_file() and p.name != "manifest.json"],
        "checks": ["unit tests run separately before grid", "actual invocation counter", "L1 lift feasibility at all iterates and trials", "conditional descent", "all-state objective and certificate recomputation", "25-point sampled Hessian bounds per trace", "reference interval containment", "three deterministic timing repetitions", "full expected grid count"],
        "result": f"{len(summaries)} records; {sum(r['status']=='converged' for r in summaries)} converged; {sum(a['points'] for a in audits)} audited states",
        "residual_risks": ["Floating-point checks use absolute tolerances up to 1e-9", "Hessian verification sampled, at most 25 states per trace", "SLSQP diagnostic is not an exact solution; its interval uses a feasible point and convex FW bound", "Wall-clock timing is machine-dependent"],
        "input_artifacts": inputs, "declared_results": [(output/"summary.json").relative_to(root).as_posix(), (output/"traces.csv.gz").relative_to(root).as_posix()]}
    dump(output/"manifest.json", manifest)
    print(json.dumps({"result": manifest["result"], "runtime_seconds": manifest["run"]["runtime_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
