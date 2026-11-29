"""Exploratory (post-hoc, not registered): simulate a screening workflow in which humans screen records one
by one in the order a model suggests, and each decision becomes a training label.

Design (fixed before the first run, 2026-11-27):
- Pool: every record of a review except development records. Humans give abstract-stage decisions
  (Cohen's abstract labels); the same screening order is scored against abstract-stage includes and
  against final (full-text) includes.
- Strategies:
    jev            static Jev 1.14 ranking (zero labels, never retrained)
    al_random      active learning from a random start: screen at random until >=1 include and >=1
                   exclude are labelled, then retrain and re-rank every BATCH records (5 seeds)
    al_jev_seed    active learning whose start (before both classes are labelled, and the first BATCH
                   records) follows the Jev ranking; features: embeddings only
    al_jev_feat    as al_jev_seed, plus Jev's P(eligible) as an extra feature
  Active-learning model: LinearSVC(C=1, class_weight="balanced", random_state=0) on L2-normalised
  Qwen3-8B embeddings, retrained every BATCH=25 records; next records = highest decision score among
  unscreened ("certainty" sampling, as in ASReview's default).
- Metric: WSS@95 over the whole pool = fraction of records left unscreened when 95% of includes are found,
  minus 0.05 (random order ~ 0). Also records screened to reach 95% and 100% of includes.

Not comparable one-to-one with the registered results (those use 30% test splits and a fixed training
budget). Run from ta-screening/:  .venv/bin/python scripts/simulate_screening.py
"""
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/simulation"
BATCH, AL_SEEDS = 25, range(5)
WORKERS = min(8, os.cpu_count() or 4)
DATA = None  # (records, embeddings, pmid index), shared with forked workers


def load():
    d = pd.read_parquet(ROOT / "data/cohen/cohen_text.parquet")
    dev = set(map(tuple, pd.read_csv(ROOT / "data/llm/dev_records.csv", dtype=str)[["review", "pmid"]].values))
    d = d[[(r, p) not in dev for r, p in zip(d.review, d.pmid)]]
    r = pd.DataFrame(map(json.loads, (ROOT / "data/llm/jev-1.14__decision__derp.jsonl").read_text().splitlines()))
    if "error" in r:
        r = r[r.error.isna()]
    r = r.drop_duplicates(["review", "pmid"], keep="last")[["review", "pmid", "score"]].rename(columns={"score": "jev"})
    d = d.merge(r, on=["review", "pmid"], how="left")
    d["jev"] = d.jev.fillna(0.0)  # unscored records go to the bottom of the Jev ranking
    vecs = np.load(ROOT / "data/embeddings/qwen3-8b.npy")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    idx = {p: i for i, p in enumerate((ROOT / "data/embeddings/qwen3-8b.pmids.txt").read_text().split())}
    return d, vecs, idx


def active_learning(X, y, start_order, n_start):
    """Screen in start_order until both classes are labelled and n_start records are screened, then retrain
    every BATCH records and screen the highest-scoring unscreened records. Returns the screening order."""
    n = len(y)
    screened, seen = [], np.zeros(n, bool)
    for i in start_order:
        if len(screened) >= n_start and 0 < y[screened].sum() < len(screened):
            break
        screened.append(i); seen[i] = True
    while len(screened) < n:
        lab = np.array(screened)
        clf = LinearSVC(C=1, class_weight="balanced", random_state=0).fit(X[lab], y[lab])
        rest = np.flatnonzero(~seen)
        nxt = rest[np.argsort(-clf.decision_function(X[rest]), kind="stable")[:BATCH]]
        screened.extend(nxt); seen[nxt] = True
    return np.array(screened)


def metrics(order, y, recall=0.95):
    hits = np.cumsum(y[order])
    k95 = int(np.searchsorted(hits, np.ceil(recall * y.sum())) + 1)
    k100 = int(np.searchsorted(hits, y.sum()) + 1)
    n = len(y)
    return {"wss95": (n - k95) / n - (1 - recall), "screened_95": k95 / n, "screened_100": k100 / n}


def review_frame(d, review):
    """Records of one review in the fixed order the screening orders index into."""
    return d[d.review == review].reset_index(drop=True)


def run_review(review):
    d, vecs, idx = DATA
    g = review_frame(d, review)
    E = vecs[[idx[p] for p in g.pmid]]
    y_abs = (g.abstract_label == "I").to_numpy().astype(int)
    targets = {"abstract": y_abs, "fulltext": (g.article_label == "I").to_numpy().astype(int)}
    jev_order = np.argsort(-g.jev.to_numpy(), kind="stable")
    runs = {("jev", 0): jev_order}
    for s in AL_SEEDS:
        runs[("al_random", s)] = active_learning(E, y_abs, np.random.default_rng(s).permutation(len(g)), 1)
    runs[("al_jev_seed", 0)] = active_learning(E, y_abs, jev_order, BATCH)
    Xf = np.hstack([E, g.jev.to_numpy()[:, None]])
    runs[("al_jev_feat", 0)] = active_learning(Xf, y_abs, jev_order, BATCH)
    rows = [{"review": review, "n": len(g), "includes": int(y.sum()), "strategy": strategy, "seed": seed,
             "target": target, **metrics(order, y)}
            for (strategy, seed), order in runs.items() for target, y in targets.items()]
    print(review, "done", flush=True)
    return rows, {f"{review}|{s}|{seed}": o for (s, seed), o in runs.items()}


def main():
    d, vecs, idx = load()
    global DATA
    DATA = (d, vecs, idx)
    reviews = sorted(d.review.unique(), key=lambda r: -(d.review == r).sum())  # largest first
    with mp.get_context("fork").Pool(WORKERS) as pool:
        results = pool.map(run_review, reviews)
    rows = [row for r, _ in results for row in r]
    orders = {k: v for _, o in results for k, v in o.items()}
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "orders.npz", **orders)  # key "review|strategy|seed" -> indices into review_frame()
    res.to_csv(OUT / "simulation_runs.csv", index=False)
    per = res.groupby(["target", "review", "strategy"]).wss95.mean().unstack("strategy").round(3)
    summ = res.groupby(["target", "strategy"])[["wss95", "screened_95", "screened_100"]].mean().round(3)
    per.to_csv(OUT / "simulation_per_review.csv")
    summ.to_csv(OUT / "simulation_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.to_string()); print(per.to_string())


if __name__ == "__main__":
    main()
