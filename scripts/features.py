"""Feature blocks from ANALYSIS_PLAN.md section 6, built without labels.

- Block B: PubMed indexing (MeSH descriptors + publication types), binary, tags seen in >= 2 records of a review.
- Block C: criteria terms (automatic 1-2-grams from the criteria, MeSH synonyms of listed drugs, a fixed
  study-design lexicon), log(1 + count) plus five summary counts.
- Method A: BM25 ranking of each review's records against its inclusion criteria (a zero-label ranker).

Everything here is fixed by the analysis plan; term lists must not be edited after seeing results.

Run from ta-screening/:  .venv/bin/python scripts/features.py   (builds the MeSH synonym cache and BM25 scores)
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rank_bm25 import BM25Okapi
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer

from llm_screen import REVIEWS, read_criteria

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cohen/cohen_text.parquet"
SYNONYMS = ROOT / "data/criteria_terms/mesh_drug_synonyms.json"
OUT = ROOT / "outputs/zero_label"

# Same tokenisation as the TF-IDF features
ANALYZER = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").build_analyzer()
UNIGRAM = TfidfVectorizer(stop_words="english").build_analyzer()
GENERIC = {"study", "studies", "include", "included", "including", "criteria", "outcome", "outcomes", "effect",
           "effects", "patients", "review", "reviews", "question", "compared", "use", "specific", "clearly", "listed"}
DESIGN_POS = ["randomized", "randomised", "double-blind", "double blind", "placebo", "controlled", "trial",
              "crossover", "cohort", "systematic review", "meta-analysis"]
DESIGN_NEG = ["editorial", "letter", "comment", "commentary", "case report", "rats", "mice", "rat", "mouse",
              "in vitro", "cell", "cells"]


def record_text(df):
    return (df.title.fillna("") + " " + df.abstract.fillna("")).tolist()


def phrase_count(texts, phrases):
    """Count whole-word, case-insensitive occurrences of each phrase in each text -> (n_texts, n_phrases)."""
    pats = [re.compile(r"(?<![a-z0-9])" + re.escape(p.lower()) + r"(?![a-z0-9])") for p in phrases]
    low = [t.lower() for t in texts]
    return np.array([[len(p.findall(t)) for p in pats] for t in low], dtype=float)


# ---------- block C ----------

def criteria_terms(review):
    inc, exc = read_criteria("derp", REVIEWS[review][0])
    terms = set(ANALYZER(inc + " " + exc))
    return sorted(t for t in terms if not set(t.split()) & GENERIC)


def intervention_words(review):
    """Candidate drug words: unigrams of the criteria's Interventions line (length >= 5, not generic)."""
    path = ROOT / "data/criteria_derp" / f"{REVIEWS[review][0]}.txt"
    line = next(l for l in path.read_text().splitlines() if l.startswith("Interventions:"))
    return sorted({w for w in UNIGRAM(line.removeprefix("Interventions:")) if len(w) >= 5 and w not in GENERIC})


def _eutils(endpoint, params):
    """NCBI E-utilities call with pacing and retries (limit: 3 requests/s without an API key)."""
    for attempt in range(6):
        time.sleep(0.5)
        r = requests.get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{endpoint}.fcgi", timeout=60,
                         params={**params, "retmode": "json", "tool": "ta-screening"})
        j = r.json() if r.ok else {}
        if "esearchresult" in j or "result" in j:
            return j
        time.sleep(2 ** attempt)
    raise RuntimeError(f"NCBI {endpoint} failed for {params}")


def mesh_synonyms(words):
    """Entry terms of the MeSH descriptor whose name or entry term equals the word, if it is a chemical/drug
    (tree numbers starting with D, or a supplementary concept). Cached; non-drug words map to []."""
    cache = json.loads(SYNONYMS.read_text()) if SYNONYMS.exists() else {}
    SYNONYMS.parent.mkdir(parents=True, exist_ok=True)
    for w in [w for w in words if w not in cache]:
        syns = []
        # main headings first, then a plain search that also reaches supplementary concepts (many newer drugs);
        # common words return many records, so check up to 20 for an exact name match
        for term in (f'"{w}"[MeSH Terms]', w):
            ids = _eutils("esearch", {"db": "mesh", "term": term, "retmax": 20})["esearchresult"]["idlist"]
            if not ids:
                continue
            res = _eutils("esummary", {"db": "mesh", "id": ",".join(ids[:20])})["result"]
            for uid in res.get("uids", []):
                d = res[uid]
                names = [t.lower() for t in d.get("ds_meshterms", [])]
                trees = [x.get("treenum", "") for x in d.get("ds_idxlinks", [])]
                is_drug = any(t.startswith("D") for t in trees) or d.get("ds_recordtype") == "supplemental-record"
                if w in names and is_drug:
                    syns = sorted(set(names) - {w})
                    break
            if syns:
                break
        cache[w] = syns
        SYNONYMS.write_text(json.dumps(cache, indent=1, sort_keys=True))  # save as we go
    return {w: cache[w] for w in words}


def block_c(df, review):
    """Criteria-term features for one review's records (rows in df order)."""
    texts = record_text(df)
    terms = criteria_terms(review)
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", vocabulary=terms, use_idf=False, norm=None)
    counts = vec.fit_transform(texts).toarray()
    syn = mesh_synonyms(intervention_words(review))
    drugs = {w: [w, *s] for w, s in syn.items() if s}  # words MeSH recognises as drugs
    drug_hits = phrase_count(texts, sorted({p for ps in drugs.values() for p in ps})) if drugs else np.zeros((len(texts), 0))
    pos, neg = phrase_count(texts, DESIGN_POS), phrase_count(texts, DESIGN_NEG)
    # distinct listed drugs mentioned (a drug counts once whichever of its names appears)
    names = sorted({p for ps in drugs.values() for p in ps})
    col = {n: i for i, n in enumerate(names)}
    distinct_drugs = np.array([sum(any(drug_hits[r, col[p]] > 0 for p in ps) for ps in drugs.values()) for r in range(len(texts))])
    summary = np.column_stack([distinct_drugs, counts.sum(1), (counts > 0).sum(1), pos.sum(1), neg.sum(1)])
    X = np.hstack([counts, drug_hits, pos, neg, summary])
    return sparse.csr_matrix(np.log1p(X))


# ---------- block B ----------

def block_b(df):
    tags = [[f"MeSH:{t}" for t in str(m).split("; ") if t] + [f"PT:{t}" for t in str(p).split("; ") if t]
            for m, p in zip(df.mesh.fillna(""), df.pubtypes.fillna(""))]
    mlb = MultiLabelBinarizer(sparse_output=True)
    X = mlb.fit_transform(tags).tocsc()
    keep = np.asarray(X.sum(0)).ravel() >= 2
    return X[:, keep].tocsr().astype(float)


# ---------- method A ----------

def bm25_scores(df, review):
    inc, _ = read_criteria("derp", REVIEWS[review][0])
    corpus = [UNIGRAM(t) or ["_empty_"] for t in record_text(df)]
    return BM25Okapi(corpus, k1=1.5, b=0.75).get_scores(UNIGRAM(inc))


def main():
    df = pd.read_parquet(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for review, g in df.groupby("review"):
        g = g.reset_index(drop=True)
        rows.append(pd.DataFrame({"review": review, "pmid": g.pmid, "score": bm25_scores(g, review)}))
        syn = mesh_synonyms(intervention_words(review))
        drugs = {w: s for w, s in syn.items() if s}
        print(f"{review:24s} criteria terms {len(criteria_terms(review)):4d} | drugs found in MeSH {len(drugs):2d}: "
              f"{', '.join(sorted(drugs))[:110]} | block C cols {block_c(g, review).shape[1]} | block B cols {block_b(g).shape[1]}")
    pd.concat(rows).to_csv(OUT / "bm25.csv", index=False)
    print(f"wrote {OUT / 'bm25.csv'}")


if __name__ == "__main__":
    main()
