# Cohen vs SYNERGY: are they the same?

**Short answer: different, but with 3 reviews in common.** SYNERGY v1.0 re-packages 3 of Cohen's 15 drug-class reviews. The other 12 Cohen reviews and the other 23 SYNERGY datasets don't overlap.

Reproduce: `.venv/bin/python scripts/profile_datasets.py` (writes `outputs/*.csv`).

## Side by side

| | Cohen et al. 2006 (JAMIA) | SYNERGY v1.0 (ASReview, 2023) |
|---|---|---|
| Reviews | 15 | 26 |
| Records | 18,733 | 169,288 |
| Included | 2,399 at abstract stage / 846 at full text | 2,834 (final inclusions) |
| Inclusion rate | 0.5% – 27% per review | 0.2% – 22% per review |
| Domain | Only drug-class effectiveness reviews (Oregon DERP, US) | Mixed: medicine, psychology, biology, computer science |
| Records per review | 310 – 3,465 | 258 – 48,375 |
| What the file holds | PMID + 2 labels (abstract decision, full-text decision); **no text** | OpenAlex ID / DOI / PMID + 1 label, **plus bundled OpenAlex records** (title ~100%, abstract 77–100%) |
| Getting text | Fetch from PubMed yourself | Already in the zip, no API calls needed |

## The overlap (matched on PMID)

| SYNERGY | Cohen review | Records (SYN / Cohen) | Includes | Label agreement |
|---|---|---|---|---|
| Chou_2003 | Opioids | 1,908 / 1,915 | 15 | 100% vs Cohen full-text label |
| Chou_2004 | Skeletal muscle relaxants | 1,630 / 1,643 | 9 | 100% vs Cohen full-text label |
| Nelson_2002 | Estrogens | 366 / 368 | 80 | 100% (here the abstract and full-text labels are identical) |

SYNERGY took Cohen's **full-text (final) label**, dropped the abstract-stage label, and lost about 7–13 records per review that wouldn't resolve in OpenAlex. Its metadata names Cohen's paper (`10.1197/jamia.M1929`) as the source.

## What this means for the TF-IDF / embeddings / LLM comparison

1. **Don't pool them naively.** Opioids, skeletal muscle relaxants and estrogens would appear twice, so drop them from one side or treat Cohen as a subset.
2. **Choose which label is the target.** Cohen offers two:
   - *Abstract-level* is what a title/abstract screener (SVM or LLM) actually sees, so it's the fairer target.
   - *Full-text* is the final answer, and the only label SYNERGY gives. A title/abstract model will look like it has "false positives" that are really papers excluded later at full text. Antihistamines is the extreme case: 92 abstract-includes but only 16 final includes.
3. **Class imbalance is extreme**, e.g. Bos_2018 has 10 / 4,878 and Brouwer_2019 has 62 / 38,114. Accuracy is meaningless here. Use recall-oriented metrics: WSS@95, work saved at a fixed recall, recall@k.
4. **Cohen is narrow and SYNERGY is broad.** Cohen tests within one style of review (drug efficacy RCTs, which fits HEOR best). SYNERGY tests generalisation across fields. LLMs might gain most on SYNERGY's varied, criteria-heavy reviews, and TF-IDF+SVM is known to do well on Cohen.
5. **Possible contamination.** Both are public and Cohen has been out since 2006, so an LLM may have seen them in training. Worth noting in any write-up.
6. **SYNERGY is cheaper to start with**, since the text is already local. Cohen needs about 18.7k PubMed fetches (about 20 minutes with E-utilities batching).

## Suggested starter subset for the model comparison

- **Cohen**: ACEInhibitors (2,544 / 7%), ADHD (851 / 10%), Statins (3,465 / 5%), using abstract labels
- **SYNERGY (non-Cohen)**: Appenzeller-Herzog_2019 (medicine), van_de_Schoot_2018 (psychology), Hall_2012 (software engineering), Muthu_2021 (high-prevalence medicine)
