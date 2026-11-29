"""Human-time comparison (ANALYSIS_PLAN.md section 7).

- Each supervised label budget expressed as screening time at 30 and 60 seconds per abstract (one screener;
  dual screening doubles it).
- Each zero-label method: actual API cost per 1,000 abstracts (from OpenRouter's per-call cost in the caches),
  WSS@95, label-equivalent, the human time that label-equivalent represents, and the screening time saved per
  1,000 abstracts at 95% recall (unscreened fraction = WSS@95 + 0.05).
Reported per set (exploration, confirmation) and label type. Methods covering fewer reviews than the set are
flagged. Run from ta-screening/ after eval_zero_label.py:  .venv/bin/python scripts/human_time.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/human_time"
SETS = {"exploration": "eval_summary_exploration.csv",
        "confirmation": "eval_summary_ACEInhibitors_Antihistamines_BetaBlockers_Estrogens_NSAIDS_O.csv"}
EXPLORATION = {"ADHD", "AtypicalAntipsychotics", "CalciumChannelBlockers", "OralHypoglycemics"}
SECONDS = (30, 60)


def cost_per_1000(method, set_name):
    if method == "bm25":
        return 0.0
    rows = [json.loads(l) for l in (ROOT / f"data/llm/{method}.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "error" not in r and (r["review"] in EXPLORATION) == (set_name == "exploration")]
    return 1000 * sum(r.get("cost") or 0 for r in rows) / max(len(rows), 1)


def hours(n_abstracts, sec):
    return n_abstracts * sec / 3600


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    budgets = pd.DataFrame([{"labels": b, **{f"hours_at_{s}s": round(hours(b, s), 2) for s in SECONDS}}
                            for b in (50, 100, 200, 400)])
    lines = ["# Human-time comparison\n", "## Label budgets as screening time (one screener; double for dual screening)\n",
             budgets.to_markdown(index=False), ""]
    allrows = []
    for set_name, f in SETS.items():
        s = pd.read_csv(ROOT / "outputs/zero_label" / f)
        n_rev = s.reviews.max()
        for _, r in s.iterrows():
            eq = r.label_equiv
            row = {"set": set_name, "target": r.target, "method": r.method.split("__")[0],
                   "reviews": f"{r.reviews}/{n_rev}", "api_cost_per_1000": round(cost_per_1000(r.method, set_name), 3),
                   "wss95": r.wss95, "label_equiv": eq}
            for sec in SECONDS:
                row[f"label_equiv_hours_{sec}s"] = round(hours(int(eq), sec), 1) if str(eq).isdigit() else None
                row[f"hours_saved_per_1000_{sec}s"] = round(hours(1000 * (r.wss95 + 0.05), sec), 1)
            allrows.append(row)
    t = pd.DataFrame(allrows)
    t.to_csv(OUT / "human_time.csv", index=False)
    for (set_name, target), g in t.groupby(["set", "target"], sort=False):
        lines += [f"## {set_name} set, {target} labels\n",
                  g.drop(columns=["set", "target"]).sort_values("wss95", ascending=False).to_markdown(index=False), ""]
    (OUT / "human_time.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
