"""Evaluate zero-label rankers on the SVMs' test splits (ANALYSIS_PLAN.md sections 4-5).

Sources: BM25 (outputs/zero_label/bm25.csv) and every LLM / decision-model cache in data/llm/ that covers all
records of the reviews it is evaluated on. For each review and seed, the test set is the same stratified 30%
split the SVMs use, minus development records.

- Ties (coarse LLM scores) are broken at random; WSS@95 / TNR@95 are averaged over 20 random tie orders
  ("random" tie-break, primary). Secondary: ties broken by the BM25 score ("bm25" tie-break, still zero-label).
- Records a model failed to score are ranked last (most conservative) and counted.
- Label-equivalent: smallest SVM label budget whose mean WSS@95 (same reviews, same test sets) reaches the
  method's mean; ">all" if none does. Reference SVM: Qwen3-8B embeddings + linear SVM.
- 95% bootstrap intervals for the paired difference (method - SVM at each budget) over (review, seed) units.

Run from ta-screening/:  .venv/bin/python scripts/eval_zero_label.py [--reviews ADHD ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from llm_screen import EXPLORATION
from svm_screening import BUDGETS, SEEDS, TARGETS, binary_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cohen/cohen_text.parquet"
OUT = ROOT / "outputs/zero_label"
REFERENCE_SVM = ROOT / "outputs/svm_qwen3-8b_runs.csv"
N_TIE_ORDERS, N_BOOT = 20, 2000
CUTOFFS = {"decision": 0.5, "rubric_soft": 4, "rubric": 4}  # each method's own include cutoff (bm25: none)


def work_saved(y, order, recall=0.95):
    """(WSS@recall, TNR@recall) for a given screening order."""
    hits = np.cumsum(y[order])
    k = int(np.searchsorted(hits, np.ceil(recall * y.sum())) + 1)
    return (len(y) - k) / len(y) - (1 - recall), (1 - y[order[k:]]).sum() / (1 - y).sum()


def ranked(score, tiebreak):
    """Order by score descending, ties by tiebreak descending."""
    return np.lexsort((-tiebreak, -score))


def load_sources():
    src = {"bm25": pd.read_csv(OUT / "bm25.csv", dtype={"pmid": str}).assign(decision=None)}
    for path in sorted((ROOT / "data/llm").glob("*.jsonl")):
        model, prompt, criteria = path.stem.split("__")
        if prompt not in ("rubric_soft", "decision", "aigner"):  # pilot-only prompt variants are not results
            continue
        r = pd.DataFrame(map(json.loads, path.read_text().splitlines()))
        if "error" in r:
            r = r[r.error.isna()]
        r = r.drop_duplicates(["review", "pmid"], keep="last")
        # aigner prompt gives decisions only: include = 1, exclude = 0 (all ties within each class)
        if prompt == "aigner":
            r["score"] = r.decision.eq("include").astype(float)
        src[f"{model}__{prompt}__{criteria}"] = r[["review", "pmid", "score", "decision"]]
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", nargs="+", default=EXPLORATION)
    reviews = ap.parse_args().reviews
    df = pd.read_parquet(DATA)
    dev = set(map(tuple, pd.read_csv(ROOT / "data/llm/dev_records.csv", dtype=str)[["review", "pmid"]].values))
    bm25 = pd.read_csv(OUT / "bm25.csv", dtype={"pmid": str}).set_index(["review", "pmid"]).score
    sources = load_sources()

    rows = []
    for name, s in sources.items():
        s = s.set_index(["review", "pmid"])
        prompt = name.split("__")[1] if "__" in name else "bm25"
        for review in reviews:
            g = df[df.review == review].reset_index(drop=True)
            keys = list(zip(g.review, g.pmid))
            present = np.array([k in s.index for k in keys])
            if present.mean() < 0.95:  # this source did not screen this review (e.g. Gemini, Aigner arm)
                continue
            score = np.array([s.score.get(k, np.nan) if k in s.index else np.nan for k in keys], dtype=float)
            missing = np.isnan(score)
            score[missing] = -np.inf  # failed records go to the bottom
            dec = np.array([s.decision.get(k) if k in s.index else None for k in keys], dtype=object)
            tb = np.array([bm25.get(k, 0.0) for k in keys])
            is_dev = np.array([k in dev for k in keys])
            for target, col in TARGETS.items():
                y = (g[col] == "I").to_numpy().astype(int)
                for seed in SEEDS:
                    _, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
                    test = test[~is_dev[test]]
                    yt, st = y[test], score[test]
                    rng = np.random.default_rng(seed)
                    rand = [work_saved(yt, ranked(st, rng.random(len(st)))) for _ in range(N_TIE_ORDERS)]
                    wss_b, tnr_b = work_saved(yt, ranked(st, tb[test]))
                    finite = np.where(np.isfinite(st), st, np.nanmin(st[np.isfinite(st)]) - 1)
                    row = {"method": name, "review": review, "target": target, "seed": seed, "n_test": len(test),
                           "n_missing": int(missing[test].sum()),
                           "wss95": np.mean([w for w, _ in rand]), "tnr95": np.mean([t for _, t in rand]),
                           "wss95_bm25tb": wss_b, "tnr95_bm25tb": tnr_b,
                           "auc": roc_auc_score(yt, finite), "ap": average_precision_score(yt, finite)}
                    if prompt in CUTOFFS or prompt == "aigner":
                        pred = (dec[test] == "include").astype(int)
                        row.update(binary_metrics(yt, pred, "default"))
                    rows.append(row)
    runs = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "exploration" if sorted(reviews) == sorted(EXPLORATION) else "_".join(sorted(reviews))[:60]
    runs.to_csv(OUT / f"eval_runs_{tag}.csv", index=False)

    # Reference SVM on the same reviews / seeds / test sets (development records already excluded there)
    svm = pd.read_csv(REFERENCE_SVM, dtype={"budget": str})
    svm = svm[svm.review.isin(reviews)]
    order = [str(b) for b in BUDGETS]
    pd.set_option("display.width", 220, "display.max_rows", 200)
    summary = []
    for target in TARGETS:
        r = runs[runs.target == target]
        sv = svm[svm.target == target]
        for (method, revs), m in r.groupby(["method", r.groupby("method").review.transform(lambda x: ",".join(sorted(set(x))))]):
            ref = sv[sv.review.isin(m.review.unique())]
            ref_mean = ref.groupby("budget").wss95.mean()[order]
            mean = m.wss95.mean()
            equiv = next((b for b in order if ref_mean[b] >= mean), ">all")
            paired = m.set_index(["review", "seed"]).wss95
            out = {"target": target, "method": method, "reviews": len(m.review.unique()), "wss95": round(mean, 3),
                   "wss95_bm25tb": round(m.wss95_bm25tb.mean(), 3), "tnr95": round(m.tnr95.mean(), 3),
                   "auc": round(m.auc.mean(), 3), "label_equiv": equiv, "missing": int(m.n_missing.max())}
            units = paired.index
            rng = np.random.default_rng(0)
            for b in ["50", "200"]:
                d = (paired - ref[ref.budget == b].set_index(["review", "seed"]).wss95.reindex(units)).to_numpy()
                boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)]
                out[f"diff_vs_svm{b}"] = f"{d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]"
            if "default_recall" in m:
                out["recall"], out["specificity"] = round(m.default_recall.mean(), 2), round(m.default_specificity.mean(), 2)
            summary.append(out)
        print(f"\n== {target} labels: reference SVM (Qwen3-8B) mean WSS@95 by budget on these reviews ==")
        print(sv.groupby("budget").wss95.mean()[order].round(3).to_frame().T.to_string(index=False))
    summ = pd.DataFrame(summary).sort_values(["target", "wss95"], ascending=[True, False])
    summ.to_csv(OUT / f"eval_summary_{tag}.csv", index=False)
    for target in TARGETS:
        print(f"\n== Zero-label methods, {target} labels (mean over reviews x 10 seeds; [95% bootstrap CI]) ==")
        print(summ[summ.target == target].drop(columns="target").to_string(index=False))


if __name__ == "__main__":
    main()
