"""Charts for the write-up (confirmation set, 11 reviews).

1. learning_curve.png: reference SVM (Qwen3-8B) WSS@95 by label budget, with zero-label methods as horizontal
   reference lines; one panel per label type.
2. cost_vs_work.png: API cost per 1,000 abstracts (log scale) vs WSS@95 (abstract labels), every zero-label
   method that covers all 11 reviews, with SVM@50 / SVM@200 as reference lines.
Palette: validated default categorical slots 1-3 (all-pairs pass); aqua is below 3:1 contrast, so every mark
is direct-labelled. Run from ta-screening/ after eval_zero_label.py and human_time.py.
"""
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/charts"
SUMMARY = ROOT / "outputs/zero_label/eval_summary_ACEInhibitors_Antihistamines_BetaBlockers_Estrogens_NSAIDS_O.csv"
CONF = ["ACEInhibitors", "Antihistamines", "BetaBlockers", "Estrogens", "NSAIDS", "Opiods", "ProtonPumpInhibitors",
        "SkeletalMuscleRelaxants", "Statins", "Triptans", "UrinaryIncontinence"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NAMES = {"jev-1.14": "Jev 1.14", "clef-flash": "Clef Flash", "ms-decision-1.1": "MS-Decision 1.1",
         "liquid-d1.2": "Liquid d1.2", "inkling-2-mini": "Inkling 2 Mini", "gpt-5.6-luna": "GPT-5.6 Luna",
         "qwen3.8-27b": "Qwen3.8-27B", "llama-3.1-8b": "Llama 3.1 8B", "bm25": "BM25 (keywords)"}
DECISION = {"jev-1.14", "clef-flash", "ms-decision-1.1", "liquid-d1.2"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False})


def load():
    s = pd.read_csv(SUMMARY)
    s = s[s.reviews == len(CONF)].copy()
    s["model"] = s.method.str.split("__").str[0]
    svm = pd.read_csv(ROOT / "outputs/svm_qwen3-8b_runs.csv", dtype={"budget": str})
    svm = svm[svm.review.isin(CONF)].groupby(["target", "budget"]).wss95.mean()
    cost = pd.read_csv(ROOT / "outputs/human_time/human_time.csv")
    cost = cost[(cost.set == "confirmation") & (cost.target == "abstract")].set_index("method").api_cost_per_1000
    return s, svm, cost


def spread(vals, gap):
    """Label positions: each label at its value, nudged apart so neighbours are at least `gap` apart."""
    items = sorted(vals.items(), key=lambda kv: kv[1])
    out, last = {}, -1e9
    for k, v in items:
        out[k] = max(v, last + gap)
        last = out[k]
    return out


def learning_curve(s, svm):
    budgets = ["50", "100", "200", "400", "all"]
    show = [("jev-1.14", BLUE, "-"), ("clef-flash", ORANGE, "-"), ("inkling-2-mini", AQUA, "-"), ("bm25", INK2, ":")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"wspace": 0.45})
    for ax, (target, title) in zip(axes, [("abstract", "Abstract-stage decisions"), ("fulltext", "Final (full-text) decisions")]):
        y = [svm[(target, b)] for b in budgets]
        ax.plot(range(5), y, color=INK, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
        ax.annotate("SVM trained on labels", (4, y[-1]), xytext=(-6, 10), textcoords="offset points", ha="right",
                    color=INK, fontweight="bold")
        vals = {m: s[(s.target == target) & (s.model == m)].wss95.iloc[0] for m, _, _ in show}
        label_y = spread(vals, gap=0.016)
        for model, col, ls in show:
            v = vals[model]
            ax.plot([-0.2, 4.3], [v, v], color=col, lw=2, ls=ls, zorder=2, clip_on=False)
            ax.plot([4.3, 4.45], [v, label_y[model]], color=col, lw=1, clip_on=False)
            ax.text(4.5, label_y[model], f"{NAMES[model]}  {v:.2f}", color=INK, va="center", ha="left", fontsize=9)
        ax.set_xticks(range(5), ["50", "100", "200", "400", "all\n(~70%)"])
        ax.set_xlim(-0.2, 4.3)
        ax.set_xlabel("Human labels used to train the SVM")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Work saved at 95% recall (WSS@95)")
    fig.suptitle("Zero-label models (lines) vs an SVM that learns from human labels",
                 x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, -0.10, "11 confirmation reviews (Cohen et al. 2006), 10 test splits each. Horizontal lines use no labels. "
             "Other zero-label methods in the results table.", color=INK2, fontsize=8.5)
    return fig


def cost_vs_work(s, svm, cost):
    a = s[(s.target == "abstract") & (s.model != "bm25")].copy()
    a["cost"] = a.model.map(cost)
    fig, ax = plt.subplots(figsize=(8, 5))
    for kind, col, sel in [("Decision model", BLUE, a.model.isin(DECISION)), ("Chat LLM", ORANGE, ~a.model.isin(DECISION))]:
        g = a[sel]
        ax.scatter(g.cost, g.wss95, s=70, color=col, edgecolor=SURFACE, linewidth=2, zorder=3, label=kind)
    label_y = spread(dict(zip(a.model, a.wss95)), gap=0.009)
    for _, r in a.iterrows():
        ax.annotate(NAMES[r.model], (r.cost, r.wss95), xytext=(r.cost * 1.12, label_y[r.model]), textcoords="data",
                    va="center", color=INK, fontsize=9)
    for b, label in [("50", "SVM, 50 labels (~25-50 min of screening)"), ("200", "SVM, 200 labels (~2-3 h)")]:
        v = svm[("abstract", b)]
        ax.axhline(v, color=INK2, lw=1.2, ls="--", zorder=1)
        ax.text(ax.get_xlim()[0] if False else 0.0125, v, label, color=INK2, fontsize=8.5, va="bottom")
    bm = s[(s.target == "abstract") & (s.model == "bm25")].wss95.iloc[0]
    ax.axhline(bm, color=INK2, lw=1.2, ls=":", zorder=1)
    ax.text(0.0125, bm, "BM25 keyword matching (free)", color=INK2, fontsize=8.5, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(0.012, 0.6)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], ["$0.02", "$0.05", "$0.10", "$0.20", "$0.50"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("API cost per 1,000 abstracts (log scale)")
    ax.set_ylabel("Work saved at 95% recall (abstract-stage)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.1), labelcolor=INK)
    ax.set_title("Paying more per abstract doesn't buy better ranking", loc="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, -0.01, "11 confirmation reviews. Methods covering all 11 reviews only.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s, svm, cost = load()
    for name, fig in [("learning_curve", learning_curve(s, svm)), ("cost_vs_work", cost_vs_work(s, svm, cost))]:
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
        print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    main()


def stopping_chart():
    """3. stopping_rules.png: work saved vs share of reviews reaching 95% recall, per stopping rule
    (active learning + Jev feature, all 15 reviews; abstract-stage includes)."""
    s = pd.read_csv(ROOT / "outputs/simulation/stopping_summary_all15.csv")
    s = s[s.strategy == "al_jev_feat"].set_index("rule")
    names = {"oracle": "Ideal stop (unknowable)", "fixed_50": "Stop at 50%", "consec_50": "50 excludes in a row",
             "consec_100": "100 in a row", "consec_200": "200 in a row", "cmh": "Statistical test (CMH 2020)"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for rule, label in names.items():
        x, y = s.loc[rule, "work_saved"], s.loc[rule, "pct_hit_abs"]
        hollow = rule == "oracle"
        ax.scatter(x, y, s=80, color=SURFACE if hollow else BLUE, edgecolor=BLUE if hollow else SURFACE,
                   linewidth=2, zorder=3)
        ax.annotate(f"{label}\n(worst recall {s.loc[rule, 'worst_abs']:.2f})", (x, y), xytext=(10, 6 if rule == "consec_200" else -4),
                    textcoords="offset points", color=INK, fontsize=9, va="center")
    ax.set_xlim(0, 0.75)
    ax.set_ylim(0, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Records left unscreened (work saved)")
    ax.set_ylabel("Reviews where 95% of includes were found")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("When to stop: the safe rule saves less than half the ideal", loc="left", color=INK, fontsize=13,
                 fontweight="bold")
    fig.text(0.01, -0.01, "Simulated screening of 15 reviews (active learning + Jev score); abstract-stage includes. "
             "Exploratory.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "stopping_rules.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "stopping_rules.svg", bbox_inches="tight")
    print("wrote", OUT / "stopping_rules.png")


if __name__ == "__main__":
    stopping_chart()
