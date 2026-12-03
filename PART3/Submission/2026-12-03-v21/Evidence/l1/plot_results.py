"""Plot the complete fixed L1 grid, retaining capped runs in both panels.

Run after benchmark completion: python Evidence/l1/plot_results.py
"""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
rows = json.loads((HERE / "aggregate.json").read_text(encoding="utf-8"))
assert len(rows) == 8 and all(r["records"] == 48 for r in rows)
labels = [r["label"] for r in rows]
colors = ["#166d9a", "#999999", "#9b6b32", "#308b62", "#69a1aa", "#ab6a87", "#8271a4", "#bd8b28"]
x = np.arange(len(rows))
with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), layout="constrained")
    axes[0].bar(x, [r["converged"] for r in rows], color=colors)
    axes[0].set_ylabel("Certified runs out of 48")
    axes[0].set_ylim(0, 52)
    axes[0].axhline(48, color="0.6", linewidth=0.6, linestyle="--")
    for i, r in enumerate(rows):
        axes[0].text(i, r["converged"]+0.7, str(r["converged"]), ha="center", fontsize=7)
    axes[1].bar(x, [r["median_seconds"] for r in rows], color=colors)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Median measured runtime (s), capped included")
    for ax in axes:
        ax.set_xticks(x, labels, rotation=65, ha="right")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    paths = []
    for extension in ("pdf", "png"):
        path = ROOT / "Paper/figures" / ("l1_comparison."+extension)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220)
        paths.append(path)
    plt.close(fig)

record = {"model_id": None,
          "command": ["python", "Evidence/l1/plot_results.py"],
          "input": {"path": "Evidence/l1/aggregate.json", "sha256": hashlib.sha256((HERE/"aggregate.json").read_bytes()).hexdigest()},
          "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "scope": "All 384 records, including capped and initial-optimum cases; runtime is effort spent, not time-to-epsilon on failed runs.",
          "outputs": [{"path": p.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
(HERE/"plot_manifest.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
print(json.dumps(record["outputs"], indent=2))
