"""Compare LLM prompt variants on one pilot sample.

For every data/llm/<model>__<prompt>__<criteria>.jsonl that covers the chosen pilot sample (see
data/llm/dev_records.csv): distinct score values, the share of records in the most common score (ties hurt
ranking), ranking AUC, and recall/specificity of include/exclude decisions, against both abstract-stage and
full-text labels.

Run from ta-screening/:  .venv/bin/python scripts/compare_llm_pilot.py --seed 1
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="pilot sample to compare on")
    seed = ap.parse_args().seed

    labels = pd.read_parquet(ROOT / "data/cohen/cohen_text.parquet")[["review", "pmid", "abstract_label", "article_label"]]
    dev = pd.read_csv(ROOT / "data/llm/dev_records.csv", dtype=str)
    sample = set(zip(*dev[dev.pilot_seed == str(seed)][["review", "pmid"]].values.T))
    rows = []
    for path in sorted((ROOT / "data/llm").glob("*.jsonl")):
        r = pd.DataFrame(map(json.loads, path.read_text().splitlines()))
        r = r[[k in sample for k in zip(r.review, r.pmid)]]
        if "error" in r:
            r = r[r.error.isna()]
        if len(r) < len(sample):  # this variant has not screened the whole sample
            continue
        model, prompt, criteria = path.stem.split("__")
        r = r.merge(labels, on=["review", "pmid"])
        inc, s = r.decision.eq("include"), r.score
        row = {"model": model, "prompt": prompt, "criteria": criteria,
               "distinct": s.nunique() if s.notna().any() else None,
               "top_tie": round(s.value_counts(normalize=True).iloc[0], 2) if s.notna().any() else None}
        for name, col in [("abs", "abstract_label"), ("ft", "article_label")]:
            y = r[col].eq("I")
            row[f"auc_{name}"] = round(roc_auc_score(y, s.fillna(-1)), 3) if s.notna().any() else None
            row[f"recall_{name}"] = round(inc[y].mean(), 2)
            row[f"spec_{name}"] = round((~inc[~y]).mean(), 2)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["model", "criteria", "prompt"])
    lab = labels.set_index(["review", "pmid"]).loc[list(sample)]
    pd.set_option("display.width", 220)
    print(f"pilot seed {seed}: {len(sample)} records; abstract-stage includes {lab.abstract_label.eq('I').sum()}, "
          f"full-text includes {lab.article_label.eq('I').sum()}\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
