"""Holm correction for the paired bootstrap comparisons.
Usage: python holm_correction.py <folder with results_all.xlsx and paired_differences_*.csv>
Family: the 13 comparisons, separately for each split and metric.
"""
import sys
from pathlib import Path
import pandas as pd

B = 1000  # bootstrap resamples used for the stored p-values
src = Path(sys.argv[1])
out = []
for split in ("val", "test"):
    d = pd.read_csv(src / f"paired_differences_{split}.csv")
    d = d[d.group == "new"]
    main = pd.read_excel(src / "results_all.xlsx", sheet_name=f"main_{split}").set_index("key")
    for metric in ("mAP50_95", "mAP50"):
        g = d[d.metric == metric].copy()
        # stored p = 2*count/B; a bootstrap p-value cannot be 0, so use 2*(count+1)/(B+1)
        g["p"] = ((g.p_value * B + 2) / (B + 1)).clip(upper=1)
        g = g.sort_values("p", kind="stable")
        m, running, adj = len(g), 0.0, []
        for i, p in enumerate(g.p):
            running = max(running, min(1.0, (m - i) * p))
            adj.append(running)
        col = main[f"{metric}_independent"]  # evaluator used in the paper
        for r, h in zip(g.itertuples(), adj):
            out.append({"split": split, "metric": metric, "comparison": r.comparison,
                        "diff_points": round(100 * (col[r.model_a] - col[r.model_b]), 2),
                        "ci_low": round(100 * r.ci_low, 2), "ci_high": round(100 * r.ci_high, 2),
                        "p_raw": round(r.p, 4), "p_holm": round(h, 4),
                        "significant_before": "yes" if r.significant else "no",
                        "significant_after_holm": "yes" if h < 0.05 else "no"})
t = pd.DataFrame(out)
t.to_csv("holm_results.csv", index=False)
print(t.to_string(index=False))
