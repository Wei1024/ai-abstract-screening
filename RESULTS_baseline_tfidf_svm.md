# Baseline 1: TF-IDF + linear SVM on Cohen (2006)

Reproduce:
```
.venv/bin/python scripts/fetch_pubmed.py         # ~5 min, titles/abstracts for 17,239 PMIDs
.venv/bin/python scripts/svm_screening.py tfidf  # ~40 s
```
Per-run results: `outputs/svm_tfidf_runs.csv`; means: `outputs/svm_tfidf_summary.csv`.

## Setup
- **Data**: all 15 Cohen reviews (18,733 records). Title + abstract from PubMed; 12% of records have no abstract (title only).
- **Features**: TF-IDF, unigrams + bigrams, `min_df=2`, sublinear tf, English stop words. Fit on each review's full text without labels (all abstracts exist at screening time).
- **Model**: `LinearSVC(class_weight="balanced", C=1, random_state=0)`, no tuning. Test records are ranked by decision score.
- **Protocol**: per review and seed (10 seeds), a stratified 30% test set. From the other 70%, train on a budget of 50 / 100 / 200 / 400 labelled records, or all of the 70%. Each budget has at least 2 includes (as if the reviewer seeded with known includes).
- **Labels**: abstract-stage decisions (primary) and final full-text decisions.
- **Metrics**: WSS@95, TNR@95 (WSS normalised for inclusion rate; Kusa et al. 2023), AUC, AP, recall@20% screened, plus binary recall/specificity at threshold 0.

## Results (mean over 15 reviews × 10 seeds)

| Label budget | 50 | 100 | 200 | 400 | all (70%) |
|---|---|---|---|---|---|
| WSS@95, abstract labels | 0.157 | 0.204 | 0.247 | 0.272 | 0.297 |
| TNR@95, abstract labels | 0.246 | 0.306 | 0.360 | 0.389 | 0.418 |
| AUC, abstract labels | 0.735 | 0.763 | 0.801 | 0.829 | 0.849 |
| WSS@95, full-text labels | 0.285 | 0.305 | 0.364 | 0.407 | 0.473 |
| TNR@95, full-text labels | 0.357 | 0.381 | 0.444 | 0.491 | 0.558 |
| AUC, full-text labels | 0.773 | 0.791 | 0.824 | 0.854 | 0.879 |

Per-review tables are printed by the script. Reviews with fewer than about 570 records reach "all" before 400 (e.g. Antihistamines, NSAIDs, Estrogens), so their curves flatten early.

## Binary metrics (abstract labels, mean over reviews)
Two cutoffs: the SVM's default (score > 0), and a cutoff set on the test ranking to reach 95% recall. The second is the same point WSS@95 uses, and it's optimistic because in practice the cutoff must be chosen without knowing the test labels. Recall lands at 0.96 rather than exactly 0.95 because small test sets round up to whole papers.

| Budget | Cutoff | Recall | Specificity | Precision | F1 | Accuracy | % flagged |
|---|---|---|---|---|---|---|---|
| 200 | default | 0.26 | 0.96 | 0.56 | 0.33 | 0.86 | 9% |
| all | default | 0.41 | 0.94 | 0.60 | 0.47 | 0.87 | 13% |
| 200 | 95% recall | 0.96 | 0.36 | 0.27 | 0.39 | 0.46 | 70% |
| all | 95% recall | 0.96 | 0.42 | 0.28 | 0.41 | 0.51 | 65% |

Full-text labels and the other budgets are printed by the script and saved in the summary CSV (`default_*`, `at95_*` columns). Accuracy is misleading here: excluding everything would score 0.80–0.98 depending on the review.

## Sanity check against Cohen et al. 2006 (Table 6, full-text labels)
Cohen's voting perceptron used binary bag-of-words + MeSH + publication type, 5×2 CV (so 50% training), and interpolated WSS@95. **Mean 0.234.** Our full-text, all-budget mean is **0.473**.

| Review | Cohen 2006 | Ours (full-text, all) |
|---|---|---|
| ADHD | 0.680 | 0.675 |
| ACEInhibitors | 0.566 | 0.603 |
| NSAIDs | 0.497 | 0.738 |
| BetaBlockers | 0.284 | 0.450 |
| ProtonPumpInhibitors | 0.277 | 0.422 |
| UrinaryIncontinence | 0.261 | 0.417 |
| Statins | 0.247 | 0.564 |
| Estrogens | 0.183 | 0.427 |
| AtypicalAntipsychotics | 0.141 | 0.178 |
| Opioids | 0.133 | 0.580 |
| CalciumChannelBlockers | 0.122 | 0.521 |
| OralHypoglycemics | 0.090 | 0.161 |
| Triptans | 0.034 | 0.678 |
| Antihistamines | 0.000 | 0.367 |
| SkeletalMuscleRelaxants | 0.000 | 0.307 |

The ordering largely holds: ADHD and ACE are easy, and atypical antipsychotics and oral hypoglycemics are hard in both. Our higher numbers are what you'd expect from training on 70% vs 50%, using TF-IDF weights and a margin-based SVM, and ranking rather than threshold-interpolated WSS. Later published SVM work on Cohen also reports large gains over the 2006 perceptron. Nothing here looks like leakage. Labels are never used before the train/test split, and the TF-IDF fit uses only text.

## What this tells us
1. **Labels matter a lot.** With 200 labels the SVM saves about 25% of screening (WSS@95) against abstract labels, and about 36% against full-text labels. Part of the gap is mechanical: abstract-stage includes are about 3× more common, which lowers the WSS ceiling. Even TNR@95, which corrects for that, still shows abstract-stage decisions are harder (0.36 vs 0.44). These labels are the fairer target for an LLM.
2. **The learning curve keeps rising** from 50 labels to all labels, with no plateau by 400 on the large reviews. This curve is what the LLM gets compared against: the budget where the SVM catches up with a zero-label LLM is the key result.
3. **Binary decisions at the default threshold are misleading.** With 70% of labels, recall at threshold 0 is only 0.41 (abstract) / 0.22 (full-text) at specificity 0.94 / 0.98. The SVM ranks well but its default cutoff is very conservative. Papers reporting binary recall and specificity for SVMs (e.g. Aigner et al. 2026) are measuring threshold choice as much as model quality, so we should compare on ranking metrics, or on binary metrics at a matched recall.
4. **Small reviews are noisy.** Skeletal muscle relaxants has 9 final includes, so its test set has about 3. WSS@95 then hinges on a single paper, and the per-review numbers swing between budgets. Report means with spread and don't over-read single reviews.

## Next
- Embeddings + SVM on the same splits (e.g. a biomedical sentence encoder such as PubMedBERT/SPECTER-style), reusing this script's protocol.
- LLM arm: zero-shot with real eligibility criteria (Aigner et al. released criteria for ADHD, atypical antipsychotics, CCBs and oral hypoglycemics), scored on the same 30% test sets.
