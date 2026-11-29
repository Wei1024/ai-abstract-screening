"""Exploratory (post-hoc, not registered): when should screeners stop? Applies stopping rules to the screening
orders saved by simulate_screening.py (outputs/simulation/orders.npz).

Design (fixed before the first run, 2026-11-27):
- A screener works through each order; their decisions are Cohen's abstract-stage labels. A rule may use only
  the decisions made so far (plus, for the calibrated rule, Jev's scores). Recall is then measured against
  abstract-stage includes and against final (full-text) includes.
- Strategies: every order in orders.npz (jev, al_random x 5 seeds, al_jev_seed, al_jev_feat).
- Rules:
    oracle        stop exactly when 95% of abstract-stage includes are found (the WSS@95 point; not usable in practice)
    fixed_50      stop after screening 50% of records
    consec_N      stop after N consecutive excludes, N = 50, 100, 200 (heuristic baselines, as in CMH 2020)
    cmh           Callaghan & Muller-Hansen (2020) ranked quasi-sampling: every 10 records, for every window of the
                  last i screened records, p = HypergeomCDF(k; N, K_tar, i) with K_tar = floor(r_seen/0.95 - r_before + 1);
                  stop when min p < 0.05 (target recall 95%, 95% confidence)
    jev_calib     estimated recall = found / (found + sum of calibrated Jev probabilities over unscreened records);
                  stop when >= 0.95 (after >= 25 records). Calibration: isotonic regression of abstract labels on
                  Jev's score, fitted on the 4 exploration reviews; reported on the 11 confirmation reviews only.
  A rule that never fires screens everything.
- Per run: share screened, work saved, recall (abstract, final), whether recall >= 95%.
Run from ta-screening/ after simulate_screening.py:  .venv/bin/python scripts/stopping_rules.py
"""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.isotonic import IsotonicRegression

from simulate_screening import OUT, load, review_frame

EXPLORATION = {"ADHD", "AtypicalAntipsychotics", "CalciumChannelBlockers", "OralHypoglycemics"}
TARGET, ALPHA, CHECK_EVERY = 0.95, 0.05, 10


def stop_oracle(y, **_):
    hits = np.cumsum(y)
    return int(np.searchsorted(hits, np.ceil(TARGET * y.sum())) + 1)


def stop_fixed(y, frac, **_):
    return int(np.ceil(frac * len(y)))


def stop_consec(y, n_run, **_):
    run = 0
    for t, v in enumerate(y, 1):
        run = 0 if v else run + 1
        if run >= n_run:
            return t
    return len(y)


def cmh_pmin(y_seen, n_total):
    """Minimum p-value over all windows of the last i screened records (CMH 2020, eqs. 8-10)."""
    t = len(y_seen)
    r_seen = y_seen.sum()
    if r_seen == 0 or t < 2:
        return 1.0
    cum = np.concatenate([[0], np.cumsum(y_seen)])
    i = np.arange(1, t)                       # window sizes
    r_before = cum[t - i]                     # includes screened before the window
    k = r_seen - r_before                     # includes inside the window
    urn = n_total - (t - i)                   # window + unscreened records
    k_tar = np.floor(r_seen / TARGET - r_before + 1).astype(int)
    p = np.zeros(len(i))
    ok = k_tar <= urn                         # otherwise H0 is impossible: p = 0
    p[ok] = hypergeom.cdf(k[ok], urn[ok], k_tar[ok], i[ok])
    return p.min()


def stop_cmh(y, **_):
    n = len(y)
    for t in range(CHECK_EVERY, n + 1, CHECK_EVERY):
        if cmh_pmin(y[:t], n) < ALPHA:
            return t
    return n


def stop_calib(y, p_cal, **_):
    remaining = np.concatenate([np.cumsum(p_cal[::-1])[::-1], [0.0]])  # remaining[t] = sum over records t..end
    found = np.cumsum(y)
    for t in range(25, len(y) + 1):
        est = found[t - 1] / max(found[t - 1] + remaining[t], 1e-9)
        if found[t - 1] > 0 and est >= TARGET:
            return t
    return len(y)


RULES = {"oracle": (stop_oracle, {}), "fixed_50": (stop_fixed, {"frac": 0.5}),
         "consec_50": (stop_consec, {"n_run": 50}), "consec_100": (stop_consec, {"n_run": 100}),
         "consec_200": (stop_consec, {"n_run": 200}), "cmh": (stop_cmh, {}), "jev_calib": (stop_calib, {})}


def main():
    d, _, _ = load()
    orders = np.load(OUT / "orders.npz")
    expl = d[d.review.isin(EXPLORATION)]
    iso = IsotonicRegression(out_of_bounds="clip").fit(expl.jev, (expl.abstract_label == "I").astype(int))
    rows = []
    for key in orders.files:
        review, strategy, seed = key.split("|")
        g = review_frame(d, review)
        o = orders[key]
        y_abs = (g.abstract_label == "I").to_numpy().astype(int)[o]
        y_ft = (g.article_label == "I").to_numpy().astype(int)[o]
        p_cal = iso.predict(g.jev.to_numpy())[o]
        for rule, (fn, kw) in RULES.items():
            if rule == "jev_calib" and review in EXPLORATION:
                continue  # calibration was fitted on these reviews
            t = fn(y_abs, p_cal=p_cal, **kw)
            rec_a, rec_f = y_abs[:t].sum() / y_abs.sum(), y_ft[:t].sum() / max(y_ft.sum(), 1)
            rows.append({"review": review, "set": "exploration" if review in EXPLORATION else "confirmation",
                         "strategy": strategy, "seed": int(seed), "rule": rule, "n": len(o), "screened": t / len(o),
                         "work_saved": 1 - t / len(o), "recall_abs": rec_a, "recall_ft": rec_f,
                         "hit_abs": rec_a >= TARGET, "hit_ft": rec_f >= TARGET})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "stopping_runs.csv", index=False)

    def summarise(x):
        # each review weighted equally: average seeds within a review first
        per = x.groupby(["strategy", "rule", "review"]).agg(
            work_saved=("work_saved", "mean"), recall_abs=("recall_abs", "mean"), recall_ft=("recall_ft", "mean"),
            hit_abs=("hit_abs", "mean"), hit_ft=("hit_ft", "mean"), min_abs=("recall_abs", "min"), min_ft=("recall_ft", "min"))
        return per.groupby(["strategy", "rule"]).agg(
            reviews=("work_saved", "size"), work_saved=("work_saved", "mean"), recall_abs=("recall_abs", "mean"),
            pct_hit_abs=("hit_abs", "mean"), worst_abs=("min_abs", "min"), recall_ft=("recall_ft", "mean"),
            pct_hit_ft=("hit_ft", "mean"), worst_ft=("min_ft", "min")).round(3)

    s_all = summarise(r[r.rule != "jev_calib"])
    s_conf = summarise(r[r.set == "confirmation"])
    s_all.to_csv(OUT / "stopping_summary_all15.csv")
    s_conf.to_csv(OUT / "stopping_summary_confirmation.csv")
    pd.set_option("display.width", 220, "display.max_rows", 100)
    print("== All 15 reviews (jev_calib excluded: calibrated on exploration) ==\n", s_all.to_string())
    print("\n== 11 confirmation reviews (incl. jev_calib) ==\n", s_conf.to_string())


if __name__ == "__main__":
    main()
