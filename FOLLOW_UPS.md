# Follow-ups (not part of the registered analysis)

Anything here is post-hoc / exploratory and must be labelled as such in the write-up.

## 1. Blinded audit of full-text includes + post-hoc sensitivity (parked 2026-11-27)
**Why:** the registered headline (C primary, A secondary) was **not confirmed** on the 11 confirmation reviews: both passed on abstract-stage labels and failed on full-text labels. Diagnosis (2026-11-27) found three causes:
- Most confirmation test sets hold only 3–15 full-text includes, so 95% recall means finding **all** of them; one include ranked near the bottom wipes out the saving for that seed. Exploration reviews were larger (30–44 test includes) and allowed 1–2 misses.
- Some full-text "includes" look like **wrong papers** (probable PMID errors in Cohen's data), e.g. UrinaryIncontinence "Pregnancy outcomes in healthy nulliparas…" and "Neonatal outcome of infants born at 23 weeks' gestation"; BetaBlockers "Endothelin-1 induces interleukin-6…"; ProtonPumpInhibitors "anti-gliadin… celiac sprue" and "Olmsted County" reflux prevalence; SkeletalMuscleRelaxants "Epilepsy, psychosis, and schizophrenia…". Not found in the matching DERP report text. Jev ranks them last (score ~0.01).
- A real criteria-vs-practice gap: pharmacokinetic and drug-interaction studies kept by reviewers for safety sections (UrinaryIncontinence, as in OralHypoglycemics).

**What the sources say (checked 2026-11-28):**
- Cohen et al. 2006 (JAMIA, https://pmc.ncbi.nlm.nih.gov/articles/PMC1447545/): the EPC's EndNote files had "semicoded" reviewer fields with "occasional data entry typographical errors". PMIDs were matched automatically with the **NCBI Batch Citation Matcher**, using author, journal, title and year. The paper reports no matching rules, no match accuracy and no manual check. Records were then filtered to the TREC 2004 Genomics MEDLINE set (1994–2003), keeping about 30–50% per review; unmatched records were dropped, but wrong matches would not have been caught. Reason fields were mapped to codes with review-specific regular expressions after discussion with the EPC reviewers. The paper doesn't discuss reviewer agreement, label error rates or how consistently the criteria were applied.
- OHSU dataset page (https://dmice.ohsu.edu/cohenaa/systematic-drug-class-review-data.html): describes the file format and the reason codes only. No errata, version notes or matching details.
- Literature search (2026-11-28, 3 web searches): found no published audit of Cohen's labels. Similar problems are reported for other datasets: Cochrane library misclassifications (medRxiv 2026.06.02.26354724), a noisy-label filter (Systematic Reviews 2024, doi 10.1186/s13643-024-02472-w), and criteria that are too vague (medRxiv 2026.02.18.26346559).
- Quotes came through a page-summarising tool; check them against the PDF before quoting publicly.
- Implication: wrong-match PMIDs are plausible and nobody has checked for them, so an audit would be new. Cheap unbiased first check: compare the journal and year in Cohen's EndNote metadata (if it is recoverable) with the PubMed record for each full-text include.

**Quick 6-suspect check (2026-11-28, internal decision aid; NOT reportable as a result, because the 6 were found through Jev's low scores):** dropped the 6 suspects above (UI 10636496, 11152906; BB 10826501; PPI 7884170, 9136821; SMR 8290087), re-ran the reference SVM and the zero-label evaluation on the 11 confirmation reviews (scratch outputs only; repo outputs untouched). Full text: Jev 0.447 -> 0.544; vs SVM@200 -0.041 [-0.091, +0.006] -> +0.022 [-0.025, +0.073] (would pass C); vs SVM@50 +0.029 [-0.015, +0.076] -> +0.088 [+0.047, +0.131] (would pass A). Abstract: vs SVM@200 +0.023 -> +0.039 [+0.009, +0.075]. All methods gained on full text (most LLMs +0.07 to +0.10; SVM@200 0.489 -> 0.522; BM25 +0.03). The changes are all in BB, PPI, SMR and UI (+0.18 to +0.42 each for Jev). Conclusion: label errors can decide the verdict, so the full audit is worth doing before any preprint or poster.

**To do:**
1. Audit **every** full-text include (all 15 reviews) for wrong-paper / PMID errors **without looking at any model's scores**: e.g. check each against the matching DERP report's reference list and evidence tables, and/or a blind topic-relevance judgement by a subagent given only the criteria and the record.
2. Re-run the zero-label evaluation and reference SVM comparison with the flagged records removed. Report as a labelled post-hoc sensitivity analysis next to the registered (unchanged) verdict.
3. Optionally report full-text results at 90% recall, or pooled across reviews, as descriptive context for the small-sample problem.

Do **not** drop only the records found through Jev's low scores: that selection is biased in Jev's favour.

## 2. Other parked items
- Zero-label arm Z2 (cosine similarity of Qwen3-8B embeddings, criteria vs record) is in the plan but was never built.
- Done 2026-11-27: Jev + active-learning workflow simulation (`scripts/simulate_screening.py`). Stopping-rule analysis added the same day (`scripts/stopping_rules.py`).
- Done 2026-11-27: registered verdict written into `ANALYSIS_PLAN.md`; all findings summarised in `RESULTS_zero_label.md`.
