"""Fetch titles/abstracts for all Cohen (2006) PMIDs from PubMed E-utilities.

Writes data/cohen/cohen_text.parquet with one row per (review, pmid) plus title, abstract, MeSH terms
and publication types.
Resumable: already-fetched PMIDs are cached in data/cohen/pubmed_cache.jsonl.

Run from ta-screening/:  .venv/bin/python scripts/fetch_pubmed.py
"""
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
COHEN_TSV = ROOT / "data/cohen/epc-ir.clean.tsv"
CACHE = ROOT / "data/cohen/pubmed_cache.jsonl"
OUT = ROOT / "data/cohen/cohen_text.parquet"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH = 200


def parse(xml_text):
    rows = {}
    for art in ET.fromstring(xml_text).iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            text = "".join(ab.itertext()).strip()
            parts.append(f"{label}: {text}" if label else text)
        mesh = [m.findtext("DescriptorName") for m in art.findall(".//MeshHeading")]
        pubtypes = [t.text for t in art.findall(".//PublicationTypeList/PublicationType")]
        rows[pmid] = {"title": title.strip(), "abstract": " ".join(parts), "mesh": "; ".join(filter(None, mesh)),
                      "pubtypes": "; ".join(filter(None, pubtypes))}
    return rows


def main():
    cohen = pd.read_csv(COHEN_TSV, sep="\t", header=None,
                        names=["review", "endnote_id", "pmid", "abstract_label", "article_label"], dtype={"pmid": str})
    cache = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            rec = json.loads(line)
            cache[rec["pmid"]] = rec
    # refetch anything cached before publication types were recorded
    todo = sorted(p for p in set(cohen.pmid) if "pubtypes" not in cache.get(p, {}))
    print(f"{len(cohen.pmid.unique())} unique PMIDs, {len(todo)} to fetch")

    with CACHE.open("a") as f:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            for attempt in range(4):
                try:
                    r = requests.post(EFETCH, data={"db": "pubmed", "id": ",".join(batch), "retmode": "xml",
                                                    "tool": "ta-screening"}, timeout=60)
                    r.raise_for_status()
                    got = parse(r.text)
                    break
                except Exception as e:  # transient NCBI errors are common; back off and retry
                    print(f"  batch {i}: {e!r}, retrying")
                    time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"batch {i} failed")
            for pmid in batch:  # record misses too, so reruns don't refetch them
                rec = {"pmid": pmid, **got.get(pmid, {"title": "", "abstract": "", "mesh": "", "pubtypes": ""})}
                cache[pmid] = rec
                f.write(json.dumps(rec) + "\n")
            print(f"  {min(i + BATCH, len(todo))}/{len(todo)}")
            time.sleep(0.4)  # stay under NCBI's 3 requests/s without an API key

    text = pd.DataFrame(cache.values())
    df = cohen.merge(text, on="pmid", how="left")
    df.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} rows; missing title {(df.title == '').mean():.1%}, "
          f"missing abstract {(df.abstract == '').mean():.1%}")


if __name__ == "__main__":
    main()
