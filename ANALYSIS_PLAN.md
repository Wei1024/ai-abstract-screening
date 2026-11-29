# Analysis plan: classic ML vs decision models vs LLMs for title/abstract screening

Written 2026-11-27, **before** the full LLM / decision-model runs and before building the feature-engineering arms. Anything decided after this date is logged under *Deviations* at the end, with the reason.

## 1. Question
**Main question:** how much screening work does each zero-label method (LLMs, decision models, a criteria-matching ranker) save, and how many hand-labelled records does a classic supervised model (SVM) need to match it?

**Secondary:** do richer features help supervised models, especially with few labels: embeddings, PubMed indexing, and terms taken from the eligibility criteria?

## 2. Data and the exploration / confirmation split
- **Cohen et al. (2006)**: 15 drug-class reviews, 18,733 records, titles and abstracts fetched from PubMed (`scripts/fetch_pubmed.py`).
- **Exploration set (4 reviews):** ADHD, AtypicalAntipsychotics, CalciumChannelBlockers, OralHypoglycemics (3,692 records). All arms are run and examined freely here. This is where the headline finding is chosen (section 5).
- **Confirmation set (11 reviews):** ACEInhibitors, Antihistamines, BetaBlockers, Estrogens, NSAIDS, Opiods, ProtonPumpInhibitors, SkeletalMuscleRelaxants, Statins, Triptans, UrinaryIncontinence (15,041 records). Used once, to test the pre-registered headline.
- **Supervised arms** use all 15 reviews (as before), reported separately for each set.
- **Gemini 4 Neon** (cost) runs on ADHD and OralHypoglycemics only, so it is exploratory only.
- **Eligibility criteria**: our own summaries of the DERP report versions that match Cohen's data (`data/criteria_derp/`, source and evidence in each file header). Criteria for the 11 confirmation reviews are written from the reports, by the same procedure, **before any zero-label method is run on them**. If a matching report version cannot be found for a review, that review is dropped from the zero-label arms and the drop is logged under *Deviations*. Aigner et al.'s criteria (`data/criteria/`) are used only in the replication arm.
- **Development set**: the 96 records drawn for prompt pilots (`data/llm/dev_records.csv`) were used to design prompts. **They are removed from every test set, for every method.** Supervised training pools are unaffected.

## 3. Labels
- **Primary**: abstract-stage decisions (what a title/abstract screener should be judged on).
- **Secondary**: final full-text decisions (what SYNERGY and most papers use).

## 4. Evaluation protocol
- **Splits** (unchanged from the baselines): for each review and seed 0–9, a stratified 30% test set; supervised models train on a budget of **50 / 100 / 200 / 400 / all** records from the remaining 70% (each budget has ≥2 includes). Splits depend only on seed and labels, so every method is scored on identical test records.
- **Zero-label methods** screen every record once; their scores are evaluated on the same test sets as the SVMs (minus the development set).
- **Primary metric: WSS@95.** Records are ranked by score; WSS@95 is the fraction of the test set left unscreened when 95% of includes are found, minus 0.05.
- **Secondary metrics**: TNR@95 (WSS normalised for inclusion rate), ROC AUC, average precision, recall at 20% screened; binary recall/specificity/precision/F1 at each method's own cutoff (SVM: score > 0; LLM rubric: score ≥ 4; decision models: P ≥ 0.5; Aigner prompt: "include") and at the 95%-recall cutoff.
- **Ties**: LLM scores are coarse. Primary: ties broken at random, WSS averaged over 20 random tie orders per test set (the expected value). Secondary: ties broken by method A's criteria similarity score (still zero-label).
- **Uncertainty**: means over (review, seed) units with 95% bootstrap intervals (2,000 resamples of review×seed units). Comparisons are paired on the same test sets. Per-review results are always shown. With 4 reviews, between-review variation is large and is reported as such, not averaged away.

## 5. Main comparison, headline choice and confirmation
**Main comparison (fixed now):** for each zero-label method, mean WSS@95 (abstract-stage labels) vs the SVM learning curve of the **reference supervised model, Qwen3-8B embeddings + linear SVM** (best embedding in `RESULTS_embeddings_svm.md`; chosen before any zero-label results existed). For each method we report the **label-equivalent**: the smallest budget at which the SVM's mean WSS@95 reaches the method's, or "> all" if it never does.

**Phase 1: exploration (4 reviews).** All arms are run and every result is examined. The headline finding is chosen freely from these results, but must:
1. be stated as a specific, testable claim (e.g. "method X saves more work than the reference SVM at 200 labels", or "decision models rank at least as well as cheap LLMs"), with the metric, label type, comparison and direction;
2. hold in at least 3 of the 4 exploration reviews and on both label types, with a bootstrap interval for the difference excluding zero.

The chosen claim is written into this file under *Registered headline* (with the date) **before** any confirmation-set result is computed.

**Phase 2: confirmation (11 reviews).** All zero-label arms are run on the 11 reviews (except Gemini), and the registered claim is tested **once**, exactly as written. The post reports whether it was confirmed. Every other confirmation-set result is reported too, but is descriptive, not a test.

## Registered headline
*Registered 2026-11-27, after phase 1 and before any confirmation-set run or result.*

**Primary (C, non-inferiority): "Jev 1.14 with zero labels is not meaningfully worse than the reference SVM trained on 200 labels."**
- Method: Jev 1.14, decision question (`decision_question()`), DERP criteria, TypeSafe provider, as frozen in `scripts/llm_screen.py`.
- Comparator: reference SVM (Qwen3-8B embeddings + linear SVM) at a budget of 200 random labels (`outputs/svm_qwen3-8b_runs.csv`).
- Metric: paired difference in WSS@95 (Jev − SVM@200) on the same test splits (10 seeds, stratified 30%, development records excluded; Jev ties broken at random, averaged over 20 orders), pooled over the 11 confirmation reviews × 10 seeds.
- Test: 95% bootstrap interval (2,000 resamples of review × seed units, as in `scripts/eval_zero_label.py`). **Confirmed if the lower bound is above −0.03 on both abstract-stage and full-text labels.** Otherwise not confirmed.
- Margin: 0.03 WSS ≈ 90 abstracts in a 3,000-record review, about an hour of dual screening, judged a negligible difference in practice.
- Exploration evidence (4 reviews): abstract +0.008 [−0.025, +0.039]; full text +0.106 [+0.043, +0.163]. Per-review difference above −0.03 in 4/4 (abstract) and 3/4 (full text; CalciumChannelBlockers −0.036).

**Secondary (A, superiority): "Jev 1.14 with zero labels saves more work than the reference SVM trained on 50 labels."**
- Same as the primary, with SVM@50 as the comparator. **Confirmed if the lower bound of the 95% interval is above 0 on both label types.**
- Exploration evidence: abstract +0.047 [+0.017, +0.075]; full text higher in 4/4 reviews.

Rules for both: all 11 confirmation reviews count, Estrogens included (its sensitivity analysis without Estrogens is reported but does not change the verdict). Records Jev fails to score are ranked last. If Jev cannot screen a review at ≥95% coverage, that review is dropped and logged under *Deviations*. Each claim is evaluated once; any re-run (e.g. a bug fix) is logged with the reason.

**Result (evaluated 2026-11-27, once): neither claim confirmed.**
- C: abstract +0.023 [−0.008, +0.058] (pass); full text −0.041 [−0.091, +0.006] (fail, lower bound below −0.03).
- A: abstract +0.082 [+0.048, +0.115] (pass); full text +0.029 [−0.015, +0.076] (fail, lower bound below 0).
- Without Estrogens: same verdicts. Details and diagnosis: `RESULTS_zero_label.md`. Later re-runs of the evaluation (to add other models) left Jev's numbers unchanged.

## 6. Arms

### 6.1 Supervised (all 15 reviews)
| Arm | Features | Classifier | Status |
|---|---|---|---|
| S1 | TF-IDF (1–2-grams, sublinear, min_df=2, English stop words) | Linear SVM | done |
| S2–S5 | PubMedBERT, Qwen3-0.6B, Qwen3-8B, OpenAI 3-large embeddings | Linear SVM | done |
| S6 | TF-IDF + **C** (criteria terms) | Linear SVM | secondary |
| S7 | TF-IDF + **B** (MeSH + publication types) | Linear SVM | secondary |
| S8 | TF-IDF + B + C | Linear SVM | secondary |
| S9 | Qwen3-8B + C | Linear SVM | secondary |
| S10 | Qwen3-8B + B + C | Linear SVM | secondary |
| S11 | TF-IDF; Qwen3-8B | Logistic regression | robustness |
| S12 | Qwen3-8B | Random forest | exploratory |

B uses PubMed metadata and C uses the criteria, so with criteria for all 15 reviews **S6–S12 run on all 15**, reported separately for the exploration and confirmation sets.

Settings, fixed now: `LinearSVC(class_weight="balanced", C=1, random_state=0)`; `LogisticRegression(class_weight="balanced", C=1, max_iter=5000)`; `RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", random_state=0)`. No tuning. When blocks are combined, each block is L2-normalised per record, then stacked.

### 6.2 Feature block B: PubMed indexing
Binary indicators for every MeSH descriptor (already fetched) and every PubMed publication type (e.g. "Randomized Controlled Trial", "Review", "Letter"; one extra PubMed fetch), restricted to tags seen in ≥2 records of the review.

### 6.3 Feature block C: criteria terms (decided now, never revised after seeing results)
1. **Automatic criteria terms**: the 1- and 2-grams of each review's `data/criteria_derp` text (inclusion + exclusion), tokenised exactly like TF-IDF, minus English stop words and this fixed generic list: *study, studies, include, included, including, criteria, outcome, outcomes, effect, effects, patients, review, reviews, question, compared, use, specific, clearly, listed*.
2. **Drug synonyms**: every drug on the criteria's `Interventions:` line is expanded with the entry terms of its MeSH descriptor (e.g. glyburide → glibenclamide), fetched from NCBI's MeSH database.
3. **Generic design lexicon**, identical for all reviews:
   - positive: *randomized, randomised, double-blind, double blind, placebo, controlled, trial, crossover, cohort, systematic review, meta-analysis*
   - negative: *editorial, letter, comment, commentary, case report, rats, mice, rat, mouse, in vitro, cell, cells*
4. **Features**: log(1 + count) of each term in title + abstract, plus five summaries: distinct listed drugs (with synonyms) mentioned, total criteria-term hits, distinct criteria terms, positive design hits, negative design hits.

No term list may be edited after this plan is written.

### 6.4 Zero-label arms (all 15 reviews unless noted; development set excluded from scoring)
| Arm | Method | Prompt / question | Provider pin | Status |
|---|---|---|---|---|
| Z1 | A: BM25 (query = criteria inclusion text; `rank_bm25`, k1=1.5, b=0.75; same tokeniser as TF-IDF) | — | local | zero-label baseline |
| Z2 | A: cosine similarity of Qwen3-8B embeddings of criteria vs record | — | Nebius | zero-label baseline |
| Z3 | Inkling 2 Mini | `rubric_soft` | PrimeIntellect fp4 | open LLM |
| Z4 | Qwen3.8-27B | `rubric_soft` | DeepInfra fp8 | open LLM |
| Z5 | Llama 3.1 8B | `rubric_soft` | CoreWeave bf16 | open LLM |
| Z6 | Llama 3.1 8B, Aigner et al.'s exact prompt + criteria (their 4 reviews only) | `aigner` | CoreWeave bf16 | replication |
| Z7 | GPT-5.6 Luna | `rubric_soft` | OpenAI flex | commercial LLM |
| Z8 | Gemini 4 Neon (ADHD + OralHypoglycemics only) | `rubric_soft`, minimal reasoning | Google AI Studio flex | frontier ceiling, exploratory only |
| Z9 | Jev 1.14 | decision question (`decision_question()`) | TypeSafe | decision model |
| Z10–Z12 | Microsoft-Decision-1.1, Clef Flash, Liquid d1.2 | decision question | Azure, Cloudflare, Liquid | decision models |

Prompts and questions are **frozen** as committed in `scripts/llm_screen.py` (`RUBRIC_SOFT_SYSTEM`, `decision_question`, `AIGNER_SYSTEM`). Temperature 0. One run per model. Estimated cost ≈ $11 (exploration) + ≈ $14 (confirmation).

## 7. Reporting
- Every arm above is reported, including arms that do poorly. Nothing is dropped after seeing results.
- The development-set pilots (prompt variants: simple, rubric, Likert, softened rubric) are reported as prompt development, not as results.
- Costs (actual, from OpenRouter's per-call cost), tokens and runtimes per arm, per review and per 1,000 abstracts.
- **Human-time comparison:** each supervised label budget is also expressed as screening time (at 30 and at 60 seconds per abstract), next to the API cost of each zero-label method and the work each saves.
- Error analysis: for the headline methods, a sample of high-scoring excludes and low-scoring includes, with the model's stated reason where available, and the human reviewers' exclusion reason code where Cohen's data gives one (1 foreign language, 2 wrong outcome, 3 wrong drug, 4 wrong population, 5 wrong publication type, 6 wrong design, 7 wrong duration, 8 background article, 9 abstract only).
- **Sensitivity analysis (pre-specified):** confirmation-set results with and without Estrogens, whose report version could not be matched by citation count (see §8).

## 8. Known limitations (stated up front)
- 15 reviews from one domain (US drug-class reviews, 2003–2005); results may not transfer to other fields (SYNERGY would test that).
- Training-data exposure: these reviews and papers have been public for 20 years; LLMs may have seen them.
- Our criteria are our own summaries of the reports; Cohen's exact label versions are inferred from citation counts (exact for AtypicalAntipsychotics; within ~3% for most others; documented in each criteria file). **Estrogens** does not match any DERP version by count (718 vs ≥1,005); its included papers fit the DERP estrogens scope (symptom relief, product comparisons), so the closest (original, 2003) version is used and the review is flagged as lower confidence. Cohen's dataset page gives no version information.
- Criteria were written by AI assistants from the report texts, without access to labels; some exclusion rules are inferred from report flow charts and are marked as such in each file.
- One run per LLM at temperature 0; provider-side changes may make reruns differ slightly.
- WSS@95 assumes the screener knows when 95% recall is reached; no stopping rule is evaluated.

## Deviations
- 2026-11-27: the 4 exploration criteria files (first written by hand, shorter) were rewritten by the same procedure as the 11 confirmation files, so both sets have the same style and detail. Originals archived in `data/criteria_derp_v1/`. The development pilots used the originals; they are development-only and excluded from scoring. Decided before any full zero-label run.
- 2026-11-27: block C drug-synonym lookup (§6.3) fixed before any block C result was computed: MeSH main headings are searched first, then a plain search reaching supplementary concepts (newer drugs such as eletriptan), checking up to 20 records for an exact name match. Known leftovers, kept as-is rather than hand-edited: a few non-drug words match MeSH (e.g. "drugs", "succinate"), and trospium is not matched (MeSH lists it as "trospium chloride").
- 2026-11-27: added the Estrogens sensitivity analysis, the human-time cost comparison and the reason-code error analysis (§7). Decided before any full zero-label run.
- 2026-11-27: extended zero-label arms from 4 to all 15 reviews, with the original 4 as an exploration set and the other 11 as a confirmation set; replaced the fixed primary representatives with a headline chosen after exploration and tested once on confirmation (section 5). Decided before any full zero-label run.
- 2026-11-27: registered the headline (section *Registered headline*) after phase 1. The primary claim is a non-inferiority claim, so section 5 criterion 2 was applied in its non-inferiority form: per-review difference above −0.03 in at least 3 of 4 reviews on both label types, and the bootstrap lower bound above −0.03, instead of an interval excluding zero. The 0.03 margin was set at this point, after seeing exploration results and before any confirmation-set run.
- 2026-11-27: added an exploratory, post-hoc screening-workflow simulation (`scripts/simulate_screening.py`): static Jev ranking vs active learning from a random start vs active learning started from the Jev ranking (with and without Jev's score as a feature), on all 15 reviews. Decided after the registered test was computed; descriptive only, not a test of any registered claim.
- 2026-11-27: added an exploratory, post-hoc stopping-rule analysis (`scripts/stopping_rules.py`) on the simulation's screening orders: fixed 50%, N consecutive excludes (50/100/200), Callaghan & Müller-Hansen (2020) ranked quasi-sampling (95% target, 95% confidence), and a rule using Jev scores calibrated (isotonic) on the 4 exploration reviews, reported on the 11 confirmation reviews only. Rules and parameters fixed before the first run; descriptive only.
- 2026-11-28: added an exploratory, post-hoc reasoning arm: GPT-5.6 Luna and Inkling 2 Mini re-run with reasoning on (OpenRouter `reasoning: {"effort": "medium"}`, otherwise identical: `rubric_soft` prompt, DERP criteria, same provider pins), on all 15 reviews; compared with their reasoning-off runs on the same test splits (`eval_zero_label.py`). Llama 3.1 8B has no reasoning mode; Gemini already ran with minimal reasoning. Qwen3.8-27B was excluded for cost (~$28 for 15 reviews, ~5× Luna, from a 50-record costing pilot); that pilot and 50-record pilots for Luna and Inkling (random sample, seed 0, not development records) were costing checks only, and the Luna/Inkling pilot records are part of their full runs. Scope decided before any full reasoning run; descriptive only.
- 2026-11-28: added a post-hoc **label audit** of all 846 final (full-text) includes in the 15 reviews, prompted by the full-text failure of the registered test (protocol fixed here, before any audit step is run). An earlier internal check that dropped 6 suspects found through Jev's low scores is not part of this audit and is not reported as a result. Steps:
  1. *Blinded topic screen.* Each include is shown to an auditor (Claude subagents, Sonnet; not one of the compared models) with only the review topic, the DERP criteria, title and abstract, in random order, with no model scores, ranks or labels. Question: "Is this paper about this review's condition and drug class at all?" (on topic / off topic / unsure). The auditor flags liberally; off topic and unsure are both flagged.
  2. *Citation check (independent of any model).* For every include, the first author's surname and publication year (from PubMed) are searched in the text of every DERP report version held for that review (`data/derp/*.txt`). Result: cited / not found.
  3. *Human adjudication* (the author) of every flagged record, with the title, the review topic and the citation evidence (including any same-author, same-year paper in the report). Groups: **A** wrong paper (off topic and not cited in any report version); **B** on topic but conflicts with the written criteria (kept: criteria-vs-practice gap); **C** false alarm (kept).
  4. *Miss check.* The author reviews 30 randomly chosen unflagged includes (seed 0) for off-topic papers, to estimate what step 1 misses.
  5. *Sensitivity analysis.* Group A records are removed from both label sets and from training and test data, and the reference SVM, the zero-label evaluation, the registered test, the simulation and the stopping rules are re-run. Reported next to the registered verdict, which is unchanged; labelled post-hoc. Only group A is removed.
  Limitation stated up front: excludes are not audited (a wrong paper labelled exclude barely affects recall).
