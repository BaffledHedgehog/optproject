"""Independent post-serialization grid/count check.

Run after benchmark completion: python Evidence/l1/verify_outputs.py
"""
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

here = Path(__file__).resolve().parent
protocol = json.loads((here / "protocol.json").read_text(encoding="utf-8"))
summary = json.loads((here / "summary.json").read_text(encoding="utf-8"))
expected = set()
for n, seed, radius, tau, start, method in itertools.product(
        protocol["dimensions"], protocol["seeds"], protocol["radii"], protocol["taus"],
        protocol["starts"], protocol["methods"]):
    pid = f"l1_n{n}_s{seed}_R{radius:g}_tau{tau:g}"
    expected.add((pid, start, method))
by_key = {(r["problem"], r["start"], r["method"]): r for r in summary}
assert len(expected) == len(by_key) == len(summary) == protocol["expected_records"]
assert set(by_key) == expected
counts = Counter()
last = {}
max_feasibility_violation = 0.0
with gzip.open(here / "traces.csv.gz", "rt", newline="", encoding="utf-8") as handle:
    for r in csv.DictReader(handle):
        key = r["problem"], r["start"], r["method"]
        assert key in by_key
        assert int(r["attempt"]) == counts[key]
        counts[key] += 1
        z = json.loads(r["x"])
        norm1 = sum(abs(v) for v in z[:-1])
        violation = max(norm1-z[-1], z[-1]-by_key[key]["radius"], 0.0)
        max_feasibility_violation = max(violation, max_feasibility_violation)
        assert violation <= 1e-10
        assert abs(norm1-float(r["l1_norm"])) <= 1e-10
        assert abs(z[-1]-float(r["t"])) <= 1e-10
        last[key] = r
assert set(counts) == expected
for key, result in by_key.items():
    assert counts[key] == result["attempts"]+1
    assert len(result["timing_seconds"]) == protocol["timing_repetitions"]
    for field in ("attempts", "updates", "rejections", "f_calls", "g_calls", "lmo_calls"):
        trace_field = "attempt" if field == "attempts" else field
        assert int(last[key][trace_field]) == result[field]
    for field in ("objective", "gap", "certificate", "lower"):
        assert float(last[key][field]) == result[field]
manifest = json.loads((here/"manifest.json").read_text(encoding="utf-8"))
for artifact in manifest["input_artifacts"]:
    path = here.parents[1] / artifact["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"] == artifact["sha256_after"]
record = {"model_id": None, "records": len(summary), "problems": len({r["problem"] for r in summary}),
          "serialized_states": sum(counts.values()), "max_serialized_feasibility_violation": max_feasibility_violation,
          "statuses": dict(Counter(r["status"] for r in summary)),
          "checks": ["Full frozen Cartesian grid exactly once", "Every compressed trajectory has attempts+1 states",
                     "Terminal serialized counters/objectives/certificates equal summary", "All serialized lifted points feasible",
                     "All expected timing repetitions retained", "Pinned execution inputs unchanged"],
          "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "input_hashes": {name: hashlib.file_digest((here/name).open("rb"), "sha256").hexdigest()
                           for name in ("summary.json", "traces.csv.gz", "protocol.json", "manifest.json")},
          "passed": True}
(here/"serialization_audit.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
print(json.dumps(record, indent=2))
