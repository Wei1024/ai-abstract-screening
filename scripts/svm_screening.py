"""Linear SVM screening on the 15 Cohen (2006) reviews, with a label-budget curve, for any feature set.

For each review and seed: hold out a stratified 30% test set, then train on `budget` labelled
records drawn from the remaining 70% (the "pool"). The SVM's decision scores rank the test set.
Splits and budgets depend only on the seed and labels, so every feature set sees identical data.

- Features: "tfidf", or the name of a cached embedding from scripts/embed.py (e.g. "pubmedbert").
- Targets: abstract-stage labels (primary; what a title/abstract screener should be judged on)
  and full-text labels (what SYNERGY and most papers use).
- TF-IDF is fit on all of a review's text without labels (everything is available at screening time).
- Every budget includes at least MIN_POS positives, mimicking a reviewer seeding with known includes.

Development records (data/llm/dev_records.csv) are dropped from every test set.

Run from ta-screening/:  .venv/bin/python scripts/svm_screening.py tfidf
                         .venv/bin/python scripts/svm_screening.py qwen3-8b+B+C --clf lr
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

import features as fb  # feature blocks B and C (ANALYSIS_PLAN.md section 6)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cohen/cohen_text.parquet"
OUT = ROOT / "outputs"
EMB = ROOT / "data/embeddings"
DEV = ROOT / "data/llm/dev_records.csv"  # prompt-development records, excluded from every test set
CLASSIFIERS = {  # settings fixed by ANALYSIS_PLAN.md; threshold = default include cutoff on the score
    "svm": (lambda: LinearSVC(class_weight="balanced", C=1.0, random_state=0), 0.0),
    "lr": (lambda: LogisticRegression(class_weight="balanced", C=1.0, max_iter=5000), 0.0),
    "rf": (lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", random_state=0, n_jobs=-1), 0.5),
}

SEEDS = range(10)
BUDGETS = [50, 100, 200, 400, "all"]
MIN_POS = 2
TARGETS = {"abstract": "abstract_label", "fulltext": "article_label"}


def wss_at(y_true, scores, recall=0.95):
    """Work saved over sampling: screen in score order until `recall` of includes is found."""
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(y_true[order])
    k = int(np.searchsorted(hits, np.ceil(recall * y_true.sum())) + 1)
    return (len(y_true) - k) / len(y_true) - (1 - recall)


def tnr_at(y_true, scores, recall=0.95):
    """Share of excludes ranked below the cutoff that reaches `recall` (normalised WSS; Kusa et al. 2023)."""
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(y_true[order])
    k = int(np.searchsorted(hits, np.ceil(recall * y_true.sum())) + 1)
    return (1 - y_true[order[k:]]).sum() / (1 - y_true).sum()


def recall_at_frac(y_true, scores, frac):
    k = max(1, int(round(frac * len(y_true))))
    return y_true[np.argsort(-scores, kind="stable")[:k]].sum() / y_true.sum()


def binary_metrics(y_true, pred, prefix):
    tp = int(((pred == 1) & (y_true == 1)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum()); tn = int(((pred == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    return {f"{prefix}_recall": rec, f"{prefix}_specificity": tn / (tn + fp), f"{prefix}_precision": prec,
            f"{prefix}_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            f"{prefix}_accuracy": (tp + tn) / len(y_true), f"{prefix}_pct_flagged": (tp + fp) / len(y_true)}


def sample_budget(y_pool, budget, rng):
    idx = np.arange(len(y_pool))
    if budget == "all" or budget >= len(idx):
        return idx
    pos = idx[y_pool == 1]
    take = rng.choice(idx, budget, replace=False)
    n_pos = y_pool[take].sum()
    if n_pos < MIN_POS:  # swap random negatives for positives
        extra = rng.choice(np.setdiff1d(pos, take), min(MIN_POS - n_pos, len(pos) - n_pos), replace=False)
        negs = take[y_pool[take] == 0]
        take = np.concatenate([take[y_pool[take] == 1], extra, rng.choice(negs, budget - n_pos - len(extra), replace=False)])
    return take


def load_embeddings(name):
    vecs = np.load(EMB / f"{name}.npy")
    pmids = (EMB / f"{name}.pmids.txt").read_text().split("\n")
    return vecs, {p: i for i, p in enumerate(pmids)}


def features_for(df, features, emb):
    """features = base[+B][+C]; base is "tfidf" or an embedding name. Each block is L2-normalised per record
    before stacking, so no block dominates by size."""
    base, *extra = features.split("+")
    if base == "tfidf":
        text = (df.title.fillna("") + " " + df.abstract.fillna("")).to_numpy()
        X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english").fit_transform(text)
    else:
        vecs, index = emb
        X = vecs[[index[p] for p in df.pmid]]
    if not extra:
        return X
    blocks = [sparse.csr_matrix(normalize(X))]
    for b in extra:
        blocks.append(normalize(fb.block_b(df) if b == "B" else fb.block_c(df, df.review.iloc[0])))
    return sparse.hstack(blocks).tocsr()


def run_review(df, features, emb, clf_name, dev):
    X = features_for(df, features, emb)
    make_clf, cutoff = CLASSIFIERS[clf_name]
    is_dev = np.array([(r, p) in dev for r, p in zip(df.review, df.pmid)])
    rows = []
    for target, col in TARGETS.items():
        y = (df[col] == "I").to_numpy().astype(int)
        for seed in SEEDS:
            pool, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
            test = test[~is_dev[test]]  # same split as before; development records just leave the test set
            rng = np.random.default_rng(seed)
            for budget in BUDGETS:
                tr = pool[sample_budget(y[pool], budget, rng)]
                clf = make_clf().fit(X[tr], y[tr])
                s = clf.predict_proba(X[test])[:, 1] if clf_name == "rf" else clf.decision_function(X[test])
                yt = y[test]
                # Operating point at 95% recall, chosen on the test ranking (the same cutoff WSS@95 uses)
                order_t = np.argsort(-s, kind="stable")
                k95 = int(np.searchsorted(np.cumsum(yt[order_t]), np.ceil(0.95 * yt.sum())) + 1)
                pred95 = np.zeros_like(yt)
                pred95[order_t[:k95]] = 1
                rows.append({
                    "target": target, "seed": seed, "budget": str(budget), "n_train": len(tr),
                    "n_train_pos": int(y[tr].sum()), "n_test": len(test), "n_test_pos": int(yt.sum()),
                    "wss95": wss_at(yt, s), "tnr95": tnr_at(yt, s), "auc": roc_auc_score(yt, s), "ap": average_precision_score(yt, s),
                    "recall_at_20pct": recall_at_frac(yt, s, 0.2),
                    **binary_metrics(yt, (s > cutoff).astype(int), "default"),
                    **binary_metrics(yt, pred95, "at95"),
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", help='base[+B][+C]: base is "tfidf" or a cached embedding name, e.g. tfidf+B+C')
    ap.add_argument("--clf", choices=list(CLASSIFIERS), default="svm")
    args = ap.parse_args()
    features, base = args.features, args.features.split("+")[0]
    emb = None if base == "tfidf" else load_embeddings(base)
    dev = set(map(tuple, pd.read_csv(DEV, dtype=str)[["review", "pmid"]].values)) if DEV.exists() else set()

    OUT.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA)
    runs = []
    for review, g in df.groupby("review"):
        for r in run_review(g.reset_index(drop=True), features, emb, args.clf, dev):
            runs.append({"review": review, **r})
        print("done", review)
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / f"{args.clf}_{features}_runs.csv", index=False)

    order = [str(b) for b in BUDGETS]
    metrics = [c for c in runs.columns if c not in ("review", "target", "seed", "budget")]
    summ = runs.groupby(["target", "review", "budget"])[metrics].mean().round(3).reset_index()
    summ.to_csv(OUT / f"{args.clf}_{features}_summary.csv", index=False)

    pd.set_option("display.width", 200, "display.max_rows", 200)
    for metric in ["wss95", "tnr95"]:
        for target in TARGETS:
            t = summ[summ.target == target].pivot(index="review", columns="budget", values=metric)[order]
            t.loc["MEAN"] = t.mean()
            print(f"\n== {metric} by label budget, {target} labels (mean of {len(SEEDS)} seeds) ==\n{t.round(3)}")
    for point, label in [("default", "SVM default cutoff (score > 0)"), ("at95", "cutoff set to reach 95% recall")]:
        cols = [f"{point}_{m}" for m in ["recall", "specificity", "precision", "f1", "accuracy", "pct_flagged"]]
        for target in TARGETS:
            t = summ[summ.target == target].groupby("budget")[cols].mean().loc[order]
            t.columns = [c.split("_", 1)[1] for c in cols]
            print(f"\n== Binary metrics, {label}, {target} labels (mean over reviews) ==\n{t.round(3)}")


if __name__ == "__main__":
    main()
