"""Reproduce the limits experiments in a temporary directory.

The default run uses only the standard library. --slow runs every test,
including generation of tex/block_plot.pdf. --extended implies --slow and
adds the np.longdouble check in bt_precision.py. No reference data are
copied into the output directory. Any failed script or byte mismatch
causes a nonzero exit. Numerical and PDF output can depend on the platform.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from itertools import zip_longest
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import monotonic

SOURCE = Path(__file__).resolve().parents[1]
# Groups in each stage can run independently. Readers follow their CSV producers.
FAST = (("two_returns", "projective", "global_check", "cover", "delta_test"),
        ("quadratic", "diffuse", "halving", "probe", "critical"),
        ("prob_examples",))
SLOW = (("blocks", "high_precision"), ("original_sets","simplex_grid"),
        ("check_halving", "check_probe", "block_plot", "penalty_blocks",
         "diabetes_grid", "halving_diabetes", "bt_precision", "paired_stop"))
ARGS = {"quadratic": ("--orbits", "120000"),
        "prob_examples": ("--steps", "100000", "--eta", "0.0001"),
        "critical": ("--steps", "10000"), "delta_test": ("--steps", "50000"),
        "paired_stop": ("--mp",)}
# All other scripts report their results on stdout, saved as <name>.txt.
OUTPUTS = {"original_sets": ("original_sets.csv",),
           "blocks": ("blocks.csv", "blocks_trace.csv"),
           "halving": ("halving.csv",), "probe": ("probe.csv",),
           "penalty_blocks": ("penalty_blocks.csv",),
           "block_plot": ("block_plot.pdf",)}
for name in ("simplex_grid", "diabetes_grid", "halving_diabetes", "bt_precision"):
    OUTPUTS[name] = (name + ".csv", name + ".txt")
EXTRA = b"Extended precision: ties, N_U, Q, f matched in all 1600 control runs.\n"
VERSIONS = {"mpmath": "1.3.0", "numpy": "2.3.5", "scipy": "1.17.0",
            "scikit-learn": "1.8.0", "matplotlib": "3.10.8"}


def environment(slow):
    print(platform.python_implementation(), platform.python_version(), platform.system(),
          platform.machine(), "(reference: CPython 3.12.16 on Linux x86_64)")
    if slow:
        for name, reference in VERSIONS.items():
            try:
                current = version(name)
            except PackageNotFoundError:
                current = "missing"
            suffix = "" if current == reference else f" (reference: {reference})"
            print(f"{name} {current}{suffix}")


def compare(work, filename, extended):
    path = Path("tex" if filename.endswith(".pdf") else "data") / filename
    expected = (SOURCE / path).read_bytes()
    actual = (work / path).read_bytes()
    if filename == "bt_precision.txt" and not extended:
        # Only the optional longdouble assertion is omitted. All CSV rows remain.
        expected = expected.removesuffix(EXTRA)
    if actual != expected:
        if path.suffix == ".pdf":
            raise ValueError(f"{path} differs in bytes")
        lines = zip_longest(expected.splitlines(True), actual.splitlines(True))
        i, (a, b) = next((i, pair) for i, pair in enumerate(lines, 1) if pair[0] != pair[1])
        raise ValueError(f"{path} line {i}: expected {a!r}, got {b!r}")


def reproduce(work, args):
    for sub in ("tests", "data", "tex"):
        (work / sub).mkdir(parents=True)
    for path in (SOURCE / "tests").glob("*.py"):
        shutil.copyfile(path, work / "tests" / path.name)
    if args.slow:
        # Inputs and reusable objective functions from the working paper.
        for rel in ("experiments/penalty.py", "results/penalty.json",
                    "experiments/relu.py", "results/cuts.csv", "results/relu_hits.csv"):
            dst = work.parent / rel
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(SOURCE.parent / rel, dst)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8",
               MPLCONFIGDIR=str(work.parent / "mpl"))

    def run(name, options):
        cmd = [sys.executable, "-B", "tests/" + name + ".py", *options]
        print("RUN", *cmd[2:], flush=True)
        return subprocess.run(cmd, cwd=work, env=env, check=True, stdout=subprocess.PIPE).stdout

    def group(names):
        failed = []
        for name in names:
            start = monotonic()
            options = ARGS.get(name, ())
            if name == "bt_precision" and args.extended:
                options = ("--extended",)
            files = OUTPUTS.get(name, (name + ".txt",))
            try:
                output = run(name, options)
                if name == "simplex_grid":
                    output = run(name, ("--summary-only",))
                if name == "original_sets":
                    (work / "data" / "original_sets.csv").write_bytes(output)
                if name + ".txt" in files:
                    (work / "data" / (name + ".txt")).write_bytes(output)
                for filename in files:
                    compare(work, filename, args.extended)
                print("OK", *files, f"({monotonic()-start:.1f} s)", flush=True)
            except (subprocess.CalledProcessError, OSError, ValueError) as err:
                print("FAIL", name, str(err), flush=True)
                if isinstance(err, subprocess.CalledProcessError) and err.stdout:
                    print(err.stdout.decode("utf-8", "replace")[-1000:], flush=True)
                failed.append(name)
        return failed

    stages = (FAST, SLOW) if args.slow else (FAST,)
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for stage in stages:
            for errors in pool.map(group, stage):
                failed.extend(errors)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))
    generated = {p.name for p in (work / "data").iterdir() if p.is_file()}
    reference = {p.name for p in (SOURCE / "data").iterdir() if p.suffix in (".csv", ".txt")}
    if args.slow and generated != reference:
        raise SystemExit(f"Unexpected data inventory: {sorted(generated ^ reference)}")
    print(f"Matched {len(generated)} of {len(reference)} data files.")
    if not args.slow:
        print("Use --slow for the remaining experiments and block_plot.pdf.")
    elif not args.extended:
        print("Skipped only the final longdouble check in bt_precision.txt. Use --extended for it.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slow", action="store_true", help="run all experiments")
    parser.add_argument("--extended", action="store_true", help="also check longdouble (implies --slow)")
    parser.add_argument("--jobs", type=int, default=3, choices=(1, 2, 3),
                        help="maximum number of concurrent scripts (default: 3)")
    args = parser.parse_args()
    args.slow = args.slow or args.extended
    if not __debug__:
        parser.error("Run without -O.")
    start = monotonic()
    environment(args.slow)
    with tempfile.TemporaryDirectory(prefix="fw-limits-") as tmp:
        reproduce(Path(tmp) / "limits", args)
    print(f"Done in {monotonic()-start:.1f} s.")


if __name__ == "__main__":
    main()
