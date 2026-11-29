"""Compare every feature set run through scripts/svm_screening.py (outputs/svm_<features>_summary.csv).

Run from ta-screening/:  .venv/bin/python scripts/compare_features.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"
ORDER = ["50", "100", "200", "400", "all"]


def main():
    # one summary per classifier + feature set, e.g. svm_tfidf, lr_qwen3-8b, svm_tfidf+B+C
    summ = pd.concat([pd.read_csv(p, dtype={"budget": str}).assign(features=p.stem.removesuffix("_summary"))
                      for pat in ("svm_*_summary.csv", "lr_*_summary.csv", "rf_*_summary.csv") for p in sorted(OUT.glob(pat))])
    out = []
    pd.set_option("display.width", 200)
    for target in ["abstract", "fulltext"]:
        s = summ[summ.target == target]
        for metric in ["wss95", "tnr95", "auc"]:
            t = s.groupby(["features", "budget"])[metric].mean().unstack()[ORDER]
            print(f"\n== {metric}, {target} labels (mean over 15 reviews) ==\n{t.round(3)}")
            out.append(t.round(3).assign(metric=metric, target=target))

        # Paired against TF-IDF on the same review and budget: how often does each embedding win?
        base = s[s.features == "svm_tfidf"].set_index(["review", "budget"]).wss95
        wins = {f: ((g.set_index(["review", "budget"]).wss95 - base) > 0).groupby(level="budget").sum()[ORDER]
                for f, g in s.groupby("features") if f != "svm_tfidf"}
        print(f"\n== reviews (of 15) where features beat TF-IDF on WSS@95, {target} labels ==\n{pd.DataFrame(wins).T}")
    pd.concat(out).to_csv(OUT / "feature_comparison.csv")


if __name__ == "__main__":
    main()
