"""Post-hoc label audit of all final (full-text) includes (protocol: ANALYSIS_PLAN.md Deviations, 2026-11-28).

  .venv/bin/python scripts/label_audit.py prepare   # PubMed metadata, citation check, blinded batches
  .venv/bin/python scripts/label_audit.py collect   # merge auditor flags + citation evidence -> review table

Outputs in outputs/label_audit/. Batches contain no model scores, ranks or labels.
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/label_audit"
ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
BATCH_SIZE = 95
# Cohen review -> (criteria file, DERP report file prefixes held in data/derp)
DERP = {"ACEInhibitors": ("ace_inhibitors", ["ACEI"]), "ADHD": ("adhd", ["ADHD"]),
        "Antihistamines": ("antihistamines", ["Antihistamines"]),
        "AtypicalAntipsychotics": ("atypical_antipsychotics", ["AAP"]),
        "BetaBlockers": ("beta_blockers", ["Beta-Blockers", "beta-blockers"]),
        "CalciumChannelBlockers": ("calcium_channel_blockers", ["CCB"]), "Estrogens": ("estrogens", ["Estrogens"]),
        "NSAIDS": ("nsaids", ["NSAIDs"]), "Opiods": ("opioids", ["Opioids"]),
        "OralHypoglycemics": ("oral_hypoglycemics", ["OH_", "Oral-Hypoglycemics"]),
        "ProtonPumpInhibitors": ("proton_pump_inhibitors", ["PPI"]),
        "SkeletalMuscleRelaxants": ("skeletal_muscle_relaxants", ["SMR"]),
        "Statins": ("statins", ["Statins"]), "Triptans": ("triptans", ["Triptans", "triptans"]),
        "UrinaryIncontinence": ("urinary_incontinence", ["OAB", "Urinary-Incontinencce"])}


def fold(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def metadata(pmids):
    rows = {}
    for i in range(0, len(pmids), 200):
        r = requests.get(ESUMMARY, params={"db": "pubmed", "id": ",".join(pmids[i:i + 200]), "retmode": "json",
                                           "tool": "ta-screening"}, timeout=60).json()["result"]
        for p in r.get("uids", []):
            a = r[p]
            authors = [x["name"] for x in a.get("authors", []) if x.get("authtype") == "Author"]
            rows[p] = {"first_author": authors[0] if authors else "", "year": (a.get("pubdate") or "")[:4],
                       "journal": a.get("source", "")}
        time.sleep(0.4)
    return rows


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", fold(s)).strip()


def surname_of(name):
    """'Locke GR 3rd' -> 'locke', 'van Gaal LF' -> 'van gaal', 'Sategna-Guidetti C' -> 'sategna guidetti'."""
    if not isinstance(name, str) or not name:
        return ""
    toks = name.split()
    while len(toks) > 1 and re.fullmatch(r"[A-Z]{1,4}|\d?(st|nd|rd|th)|Jr|Sr|II|III", toks[-1]):
        toks.pop()
    return norm(" ".join(toks))


def citation_hits(text, surname, year, title):
    """Evidence that the record is cited in a report: the surname within 400 characters before the year
    (reference entries wrap across lines), or the first 8 words of the title. text is norm()-ed."""
    hits = []
    if surname and year:
        for m in re.finditer(r"\b" + re.escape(surname) + r"\b", text):
            if year in text[m.end(): m.end() + 400]:
                hits.append("author+year: " + text[max(0, m.start() - 20): m.end() + 200])
    words = norm(title).split()[:8]
    if len(words) >= 5:
        k = text.find(" ".join(words))
        if k >= 0:
            hits.append("title: " + text[max(0, k - 80): k + 160])
    return hits


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(ROOT / "data/cohen/cohen_text.parquet")
    inc = d[d.article_label == "I"].reset_index(drop=True)
    meta = metadata(sorted(set(inc.pmid)))
    inc = inc.join(pd.DataFrame([meta.get(p, {}) for p in inc.pmid]))
    reports = {f: norm(f.read_text(errors="ignore")) for f in (ROOT / "data/derp").glob("*.txt")}
    cited, evidence = [], []
    for _, r in inc.iterrows():
        surname = surname_of(r.first_author)
        texts = [t for f, t in reports.items() if any(f.name.startswith(p) for p in DERP[r.review][1])]
        hits = [h for t in texts for h in citation_hits(t, surname, str(r.year), r.title)]
        cited.append(bool(hits)); evidence.append(" | ".join(hits[:3]))
    inc["cited_in_derp"], inc["citation_evidence"] = cited, evidence
    inc["audit_id"] = [f"r{i:04d}" for i in range(len(inc))]
    inc[["audit_id", "review", "pmid", "first_author", "year", "journal", "title", "cited_in_derp",
         "citation_evidence"]].to_csv(OUT / "includes.csv", index=False)
    # blinded batches: random order, topic + criteria + title + abstract only
    from llm_screen import REVIEWS, read_criteria
    order = np.random.default_rng(0).permutation(len(inc))
    for b in range(0, len(order), BATCH_SIZE):
        recs, crit = [], {}
        for i in order[b:b + BATCH_SIZE]:
            r = inc.iloc[i]
            cfile, topic = REVIEWS[r.review]
            incl, excl = read_criteria("derp", cfile)
            crit[topic] = {"inclusion_criteria": incl, "exclusion_criteria": excl}
            recs.append({"audit_id": r.audit_id, "review_topic": topic, "title": r.title, "abstract": r.abstract or ""})
        (OUT / f"batch_{b // BATCH_SIZE:02d}.json").write_text(
            json.dumps({"criteria_by_topic": crit, "records": recs}, indent=1, ensure_ascii=False))
    print(f"{len(inc)} includes; cited in a DERP report: {inc.cited_in_derp.sum()}; "
          f"batches: {(len(order) + BATCH_SIZE - 1) // BATCH_SIZE}")
    print(inc.groupby("review").cited_in_derp.agg(["size", "sum"]).to_string())


def collect():
    inc = pd.read_csv(OUT / "includes.csv", dtype=str)
    flags = pd.concat([pd.read_json(f) for f in sorted(OUT.glob("flags_*.json"))])
    m = inc.merge(flags, on="audit_id", how="left")
    print("auditor verdicts:", m.verdict.value_counts(dropna=False).to_dict())
    flagged = m[m.verdict.isin(["off topic", "unsure"])].sort_values(["review", "cited_in_derp"])
    flagged.to_csv(OUT / "flagged_for_review.csv", index=False)
    unflagged = m[m.verdict == "on topic"].sample(30, random_state=0)
    unflagged[["audit_id", "review", "pmid", "title"]].to_csv(OUT / "miss_check_sample.csv", index=False)
    print(f"flagged: {len(flagged)} (not cited: {(flagged.cited_in_derp == 'False').sum()})")


if __name__ == "__main__":
    {"prepare": prepare, "collect": collect}[sys.argv[1]]()
