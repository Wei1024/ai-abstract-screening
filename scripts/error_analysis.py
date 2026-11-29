"""Error analysis (ANALYSIS_PLAN.md section 7) for the headline method, Jev 1.14.

1. Quantitative: for records the humans excluded, Jev's score by Cohen's exclusion reason code, at the abstract
   stage (code in the abstract column) and at full text (abstract include, code in the article column).
   Reported: n, mean P(eligible), share Jev would include (P >= 0.5), share ranked in Jev's top 20% of the review.
2. Sample (fixed rule, decided before looking): per review, the 3 highest-scoring abstract-stage excludes and the
   3 lowest-scoring final includes, with the human reason code. Jev's Decisions API returns a probability only,
   so there is no model-stated reason.

Run from ta-screening/:  .venv/bin/python scripts/error_analysis.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/error_analysis"
CODES = {"1": "foreign language", "2": "wrong outcome", "3": "wrong drug", "4": "wrong population",
         "5": "wrong publication type", "6": "wrong design", "7": "wrong duration", "8": "background article",
         "9": "abstract only", "E": "no code given"}
EXPLORATION = {"ADHD", "AtypicalAntipsychotics", "CalciumChannelBlockers", "OralHypoglycemics"}


def load():
    raw = pd.read_csv(ROOT / "data/cohen/epc-ir.clean.tsv", sep="\t", header=None, dtype=str,
                      names=["review", "endnote_id", "pmid", "abs_code", "art_code"])
    d = pd.read_parquet(ROOT / "data/cohen/cohen_text.parquet")
    d = d.merge(raw[["review", "pmid", "abs_code", "art_code"]].drop_duplicates(["review", "pmid"]), on=["review", "pmid"])
    dev = set(map(tuple, pd.read_csv(ROOT / "data/llm/dev_records.csv", dtype=str)[["review", "pmid"]].values))
    d = d[[(r, p) not in dev for r, p in zip(d.review, d.pmid)]]
    r = pd.DataFrame(map(json.loads, (ROOT / "data/llm/jev-1.14__decision__derp.jsonl").read_text().splitlines()))
    if "error" in r:
        r = r[r.error.isna()]
    r = r.drop_duplicates(["review", "pmid"], keep="last")[["review", "pmid", "score"]]
    d = d.merge(r, on=["review", "pmid"])
    d["top20"] = d.groupby("review").score.rank(ascending=False, pct=True) <= 0.2
    d["set"] = d.review.map(lambda x: "exploration" if x in EXPLORATION else "confirmation")
    return d


def by_code(x, col):
    t = x.groupby(col).agg(n=("score", "size"), mean_p=("score", "mean"), jev_includes=("score", lambda s: (s >= 0.5).mean()),
                           in_top20=("top20", "mean")).round(3)
    t.index = [f"{c} {CODES.get(c, '')}" for c in t.index]
    return t


def main():
    d = load()
    OUT.mkdir(parents=True, exist_ok=True)
    abs_exc = d[d.abs_code != "I"]
    ft_exc = d[(d.abs_code == "I") & (d.art_code != "I")]
    inc = d[d.art_code == "I"]
    lines = ["# Error analysis: Jev 1.14 (all 15 reviews, development records excluded)\n"]
    for name, x, col in [("Abstract-stage excludes, by reason code", abs_exc, "abs_code"),
                         ("Full-text excludes (passed abstract screening), by reason code", ft_exc, "art_code")]:
        t = by_code(x, col)
        t.to_csv(OUT / f"{col}_by_reason.csv")
        lines += [f"## {name}\n", t.to_markdown(), ""]
    ref = pd.DataFrame({"n": [len(inc)], "mean_p": [inc.score.mean()], "jev_includes": [(inc.score >= 0.5).mean()],
                        "in_top20": [inc.top20.mean()]}, index=["final includes (reference)"]).round(3)
    lines += ["## Reference: final includes\n", ref.to_markdown(), ""]
    for s in ["exploration", "confirmation"]:
        lines += [f"## Abstract-stage excludes by reason, {s} set\n", by_code(abs_exc[abs_exc.set == s], "abs_code").to_markdown(), ""]

    hi = abs_exc.sort_values("score", ascending=False).groupby("review").head(3).assign(kind="high-scoring exclude", code=lambda x: x.abs_code)
    lo = inc.sort_values("score").groupby("review").head(3).assign(kind="low-scoring final include", code="I")
    sample = pd.concat([hi, lo])[["review", "kind", "pmid", "score", "code", "title"]].sort_values(["review", "kind", "score"])
    sample["reason"] = sample.code.map(CODES).fillna("include")
    sample.to_csv(OUT / "sample.csv", index=False)
    (OUT / "error_analysis.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nsample: {len(sample)} records -> {OUT / 'sample.csv'}")
    print(hi.code.map(CODES).value_counts().to_string())


if __name__ == "__main__":
    main()
