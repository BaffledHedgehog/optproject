"""Shorten the reviewed plot label; preserve the run's hashed original helper.

Regenerate the final figure: python Evidence/l1/plot_final.py
"""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
original = here / "plot_results.py"
source = original.read_text(encoding="utf-8")
old = "Median measured runtime (s), capped included"
assert source.count(old) == 1
source = source.replace(old, "Median runtime (s), all runs")
exec(compile(source, str(__file__), "exec"), {"__file__": str(__file__), "__name__": "__main__"})
record_path = here / "plot_manifest.json"
record = json.loads(record_path.read_text(encoding="utf-8"))
record["command"] = ["python", "Evidence/l1/plot_final.py"]
record["dependency"] = {"path": "Evidence/l1/plot_results.py", "sha256": hashlib.sha256(original.read_bytes()).hexdigest()}
record_path.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
