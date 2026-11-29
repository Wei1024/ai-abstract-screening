"""Profile the Cohen (2006) and SYNERGY (v1.0) screening datasets and check their overlap.

Run from ta-screening/:  .venv/bin/python scripts/profile_datasets.py
"""
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COHEN_TSV = ROOT / "data/cohen/epc-ir.clean.tsv"
SYNERGY_DIR = ROOT / "data/synergy/raw/synergy-dataset-1.0"
OUT = ROOT / "outputs"


def load_cohen():
    # Columns per Cohen et al. 2006: review, EndNote id, PMID, abstract-level decision, full-text decision
    df = pd.read_csv(COHEN_TSV, sep="\t", header=None,
                     names=["review", "endnote_id", "pmid", "abstract_label", "article_label"])
    df["pmid"] = df["pmid"].astype(str)
    return df


def load_synergy():
    frames, works_stats = [], []
    for d in sorted(p for p in SYNERGY_DIR.iterdir() if p.is_dir()):
        meta = json.loads((d / "metadata.json").read_text())
        lab = pd.read_csv(d / "labels.csv")
        lab["dataset"] = d.name
        lab["pmid"] = lab["pmid"].astype("object").map(lambda u: str(u).rsplit("/", 1)[-1] if pd.notna(u) else None)
        frames.append(lab)

        # Title/abstract availability from the bundled OpenAlex works
        n_works = n_title = n_abs = 0
        for z in d.glob("works_*.zip"):
            with zipfile.ZipFile(z) as zf:
                for name in zf.namelist():
                    for w in json.loads(zf.read(name)):
                        n_works += 1
                        n_title += bool(w.get("title"))
                        n_abs += bool(w.get("abstract_inverted_index"))
        concepts = meta["data"].get("concepts", {}).get("included", [])
        works_stats.append({
            "dataset": d.name,
            "source_collection": meta.get("collection", {}).get("doi"),
            "top_concept": concepts[0]["display_name"] if concepts else None,
            "works_in_zip": n_works,
            "pct_with_title": round(100 * n_title / max(n_works, 1), 1),
            "pct_with_abstract": round(100 * n_abs / max(n_works, 1), 1),
        })
    return pd.concat(frames, ignore_index=True), pd.DataFrame(works_stats)


def main():
    OUT.mkdir(exist_ok=True)
    cohen = load_cohen()
    syn, works = load_synergy()

    c = cohen.groupby("review").agg(
        n=("pmid", "size"),
        incl_abstract=("abstract_label", lambda s: (s == "I").sum()),
        incl_fulltext=("article_label", lambda s: (s == "I").sum()),
    )
    c["pct_incl_abstract"] = (100 * c.incl_abstract / c.n).round(1)
    c["pct_incl_fulltext"] = (100 * c.incl_fulltext / c.n).round(1)

    s = syn.groupby("dataset").agg(
        n=("label_included", "size"),
        incl=("label_included", "sum"),
        pct_pmid=("pmid", lambda x: round(100 * x.notna().mean(), 1)),
    )
    s["pct_incl"] = (100 * s.incl / s.n).round(1)
    s = s.join(works.set_index("dataset"))

    # Overlap: match SYNERGY datasets to Cohen reviews by shared PMIDs
    cohen_sets = {r: set(g.pmid) for r, g in cohen.groupby("review")}
    rows = []
    for ds, g in syn.groupby("dataset"):
        pm = set(g.pmid.dropna())
        best = max(cohen_sets, key=lambda r: len(pm & cohen_sets[r]))
        shared = pm & cohen_sets[best]
        if len(shared) < 50:
            continue
        cg = cohen[(cohen.review == best) & cohen.pmid.isin(shared)].set_index("pmid")
        sg = g.dropna(subset=["pmid"]).drop_duplicates("pmid").set_index("pmid").loc[list(shared)]
        syn_inc = sg.label_included == 1
        rows.append({
            "synergy": ds, "cohen_review": best,
            "synergy_n": len(g), "cohen_n": len(cohen_sets[best]), "shared_pmids": len(shared),
            "synergy_incl": int(g.label_included.sum()),
            "agree_w_cohen_fulltext": round(100 * (syn_inc == (cg.loc[sg.index].article_label == "I")).mean(), 1),
            "agree_w_cohen_abstract": round(100 * (syn_inc == (cg.loc[sg.index].abstract_label == "I")).mean(), 1),
        })
    overlap = pd.DataFrame(rows)

    c.to_csv(OUT / "cohen_profile.csv")
    s.to_csv(OUT / "synergy_profile.csv")
    overlap.to_csv(OUT / "overlap.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("== Cohen 2006 ==\n", c.sort_values("n"), "\n")
    print("totals:", len(cohen), "records,", cohen.review.nunique(), "reviews,",
          (cohen.abstract_label == "I").sum(), "abstract-incl,", (cohen.article_label == "I").sum(), "fulltext-incl\n")
    print("== SYNERGY v1.0 ==\n", s.sort_values("n"), "\n")
    print("totals:", len(syn), "records,", syn.dataset.nunique(), "datasets,", int(syn.label_included.sum()), "included\n")
    print("== Overlap ==\n", overlap)


if __name__ == "__main__":
    main()
