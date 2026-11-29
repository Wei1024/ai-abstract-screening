# Results: zero-label methods vs supervised SVM (exploration + confirmation)

Written 2026-11-27. Numbers come from the files under `outputs/` (listed at the end); re-run the scripts to regenerate them. Labels: **registered** = the pre-registered test (ANALYSIS_PLAN.md, *Registered headline*); **descriptive** = other confirmation-set results; **exploratory** = post-hoc analyses added after the registered test.

Metrics: WSS@95 = fraction of records left unscreened when 95% of includes are found, minus 0.05. TNR@95 = specificity at 95% recall. WSS@95 = (1 − prevalence) × (TNR@95 − 0.05), so the two rank methods identically within a review. "Abstract" = Cohen's abstract-stage labels; "full text" = final inclusion labels. Reference SVM = Qwen3-8B embeddings + linear SVM.

## 1. Registered test (11 confirmation reviews × 10 seeds) — NOT CONFIRMED

| Claim | Abstract-stage | Full text | Verdict |
|---|---|---|---|
| C (primary): Jev 1.14 non-inferior to SVM@200 (lower bound > −0.03) | +0.023 [−0.008, +0.058] pass | −0.041 [−0.091, +0.006] fail | **Not confirmed** |
| A (secondary): Jev 1.14 better than SVM@50 (lower bound > 0) | +0.082 [+0.048, +0.115] pass | +0.029 [−0.015, +0.076] fail | **Not confirmed** |

Without Estrogens (pre-specified sensitivity): unchanged (SVM@50: +0.084 / +0.026; SVM@200: +0.028 / −0.044).

Exploration (4 reviews) had shown zero-label methods relatively *stronger* on full-text labels; this did not generalise.

### Why full text failed (diagnosis, exploratory)
1. **Few includes per test set.** 9 of 11 confirmation reviews have 3–15 full-text includes per 30% test split, so 95% recall = 100% recall; one include ranked near the bottom wipes out a seed. Exploration reviews were larger (30–44 test includes, 1–2 misses allowed). Jev's AUC is often close to the SVM's while its WSS@95 collapses (ACEInhibitors full text: AUC 0.905 vs 0.939; WSS@90 0.740 vs WSS@95 0.331).
2. **Probable wrong papers in Cohen's data (PMID errors).** Full-text "includes" unrelated to the review, absent from the matching DERP report text, scored ~0.01 by Jev: UrinaryIncontinence "Pregnancy outcomes in healthy nulliparas who developed hypertension…" (PMID 10636496), "Neonatal outcome of infants born at 23 weeks' gestation" (11152906); BetaBlockers "Endothelin-1 induces interleukin-6 release…" (10826501); ProtonPumpInhibitors "anti-gliadin… celiac sprue" (7884170), "Olmsted County" reflux prevalence (9136821); SkeletalMuscleRelaxants "Epilepsy, psychosis, and schizophrenia…".
3. **Criteria vs practice.** Reviewers kept pharmacokinetic / drug-interaction studies for safety sections (UrinaryIncontinence; OralHypoglycemics in exploration), which the written criteria exclude. The OralHypoglycemics DERP report itself is inconsistent: eligibility says drug-interaction studies are eligible, the flow diagram excludes pharmacokinetic studies, and the text cites healthy-volunteer crossover studies.

Per-review Jev − SVM@200 (full text) ranged from −0.23 (UrinaryIncontinence) to +0.15 (SkeletalMuscleRelaxants).

## 2. Confirmation set, all methods (descriptive)

| Method | Abstract WSS@95 | vs SVM@50 | vs SVM@200 | Full-text WSS@95 | vs SVM@50 | vs SVM@200 | Cost / 1,000 abstracts |
|---|---|---|---|---|---|---|---|
| Clef Flash | 0.325 | +0.093 [+0.059, +0.127] | +0.035 [+0.003, +0.071] | 0.491 | +0.072 [+0.030, +0.119] | +0.002 [−0.042, +0.046] | $0.046 |
| Jev 1.14 | 0.313 | +0.082 | +0.023 | 0.447 | +0.029 | −0.041 | $0.059 |
| Inkling 2 Mini | 0.273 | +0.041 | −0.017 | 0.443 | +0.025 | −0.046 | $0.050 |
| MS-Decision 1.1 | 0.269 | +0.037 | −0.021 | 0.429 | +0.011 | −0.060 | $0.046 |
| GPT-5.6 Luna | 0.256 | +0.024 | −0.034 | 0.449 | +0.030 | −0.040 | $0.185 |
| Qwen3.8-27B | 0.238 | +0.006 | −0.052 | 0.469 | +0.051 | −0.020 | $0.315 |
| Liquid d1.2 | 0.198 | −0.033 | −0.091 | 0.393 | −0.025 | −0.096 | $0.022 |
| BM25 | 0.140 | −0.092 | −0.150 | 0.378 | −0.040 | −0.111 | free |
| Llama 3.1 8B | 0.129 | −0.102 | −0.161 | 0.387 | −0.031 | −0.102 | $0.297 |

Reference SVM on these reviews (abstract): 0.232 / 0.262 / 0.290 / 0.315 / 0.338 at 50 / 100 / 200 / 400 / all; full text: 0.418 / 0.434 / 0.489 / 0.506 / 0.533. Full CIs: `outputs/zero_label/eval_summary_ACEInhibitors_…csv`.

Key points:
- **Clef Flash is best on the confirmation set**, and beats SVM@50 on both label types (what claim A predicted for Jev). Descriptive only, not a confirmed claim.
- **Best-model flip:** Clef − Jev was −0.013 (abstract) / −0.055 (full text) in exploration, with Jev ahead in 4/4 reviews; on confirmation +0.012 / +0.043 (Clef ahead in 7/11 and 8/11). Pooled over 15 reviews: +0.005 [−0.006, +0.016] / +0.017 [+0.001, +0.034], essentially tied. A winner picked on 4 reviews did not stay the winner.
- **Decision models vs chat LLMs (all 15 reviews):** all four of each: +0.049 [+0.036, +0.062] abstract, +0.020 [+0.004, +0.037] full text; without Llama: +0.015 / −0.002; best two each (Clef+Jev vs Inkling+Luna): +0.048 [+0.032, +0.064] / +0.026 [+0.007, +0.044]. Model choice within a group matters as much as the group; intervals cover review/seed variation only, not the choice of models, so no category-level generalisation.
- **Cost does not buy ranking:** the two most expensive models (Qwen, Llama) are among the weakest on abstract labels; Llama 3.1 8B is below BM25.
- **Own-cutoff decisions are unsafe:** at each model's own include/exclude cutoff, recall is 0.48–0.79 (abstract); e.g. Jev 0.72 recall / 0.73 specificity, Qwen 0.55 / 0.86. Use models to rank, not to decide. Accuracy is misleading (excluding everything gives 77–89%).
- **Total API spend:** confirmation $15.33; whole study ≈ $27 (incl. exploration and pilots).

## 3. Error analysis: Jev 1.14 by Cohen reason code (all 15 reviews)
Share of human abstract-stage excludes that Jev would include (P ≥ 0.5): wrong population 7%, wrong drug 22%, wrong design 33%, wrong publication type 37%, foreign language 44%, wrong duration 45%, wrong outcome 47%, background article 52% (final includes: 85%). Most excludes (12,910 of ~16,000) carry no reason code.
Reading: Jev catches what the title/abstract shows (population, drug); it misses what the abstract does not show (language, publication type, duration, outcome detail). Idea to test: pass PubMed language and publication-type metadata. Details and a 90-record sample: `outputs/error_analysis/`.

## 4. Human time (pre-specified)
Label budgets at 30–60 s/abstract (one screener): 50 = 0.4–0.8 h, 100 = 0.8–1.7 h, 200 = 1.7–3.3 h, 400 = 3.3–6.7 h. Confirmation, abstract labels: Jev matches SVM@400 (3.3–6.7 h of labelling) for $0.06 per 1,000 abstracts and saves 3.0–6.0 h per 1,000 abstracts per screener at 95% recall; Clef saves 3.1–6.2 h. Table: `outputs/human_time/human_time.md`.

## 5. Workflow simulation (exploratory, post-hoc; all 15 reviews, whole review screened in suggested order)
WSS@95 — abstract includes / final includes: Jev only 0.326 / 0.438; active learning, random start 0.321 / 0.493; active learning, Jev start 0.328 / 0.498; **active learning + Jev score as feature 0.319 / 0.530**.
- Final includes: AL + Jev feature beats Jev alone by +0.092 [+0.027, +0.176] (11/15 reviews) and plain active learning by +0.037 [+0.003, +0.069] (11/15) ≈ 1 h of dual screening per average review. Abstract includes: all strategies level.
- Classic active learning already captures most of the benefit; Jev's value is the zero-label start and a modest boost as a feature. Starting order alone barely matters.
- With an ideal stop at 95% of final includes: median 40% of records screened (worst review 87%); Jev + AL skips 63% of 18,637 records ≈ 13–26 h of dual screening per average review (~1,240 records). Savings only materialise with a stopping rule, which was not tested.

## 5b. Stopping rules (exploratory, post-hoc; `scripts/stopping_rules.py`)
Rules applied to the simulation's screening orders; screeners' decisions = abstract-stage labels. Strategy shown: active learning + Jev feature, all 15 reviews (each review weighted equally; random-start AL averaged over 5 seeds).

| Rule | Work saved | Reviews reaching 95% abstract recall | Worst abstract recall | Mean final-include recall |
|---|---|---|---|---|
| Ideal stop (oracle, unknowable) | 36.9% | 100% | 0.95 | 0.978 |
| Statistical test (Callaghan & Müller-Hansen 2020) | 15.8% | 93% | 0.94 | 0.998 |
| 200 excludes in a row | 17.6% | 80% | 0.88 | 0.984 |
| 100 excludes in a row | 25.3% | 73% | 0.75 | 0.983 |
| 50 excludes in a row | 38.3% | 53% | 0.62 | 0.963 |
| Stop at 50% of records | 50.0% | 13% | 0.77 | 0.946 |

- The only rule with a statistical basis (CMH) is reliable (95% target met in 14/15 reviews; worst 0.94; final-include recall 0.998) but saves ~16% of records, about 40% of the ideal 37%. Other strategies: CMH saves 14–15% with 100% of reviews reaching 95%. Matches CMH 2020's own figures (17% saved).
- "N excludes in a row" heuristics trade reliability for savings and can fail badly: with a random start, "50/100 in a row" sometimes stopped before any include was found (worst recall 0.00–0.01).
- Stopping at a fixed 50% rarely reaches 95% recall.
- Jev-calibrated rule (isotonic on exploration reviews, confirmation only): with Jev-only ordering it saved 23% but met the target in only 64% of reviews (worst 0.89); with active-learning orders it was over-cautious (13% saved, 100% met). Not better than CMH.
- In hours: CMH's ~16% ≈ 190 records on an average review (~1,240 records) ≈ 3–6 h of dual screening (30–60 s/abstract), versus 13–26 h at the unknowable ideal stop (final includes). Realistic, reliable savings are a fraction of the headline WSS@95 numbers.
- Chart: `outputs/charts/stopping_rules.png`. Full tables: `outputs/simulation/stopping_summary_all15.csv`, `stopping_summary_confirmation.csv`.

## 5c. Reasoning on vs off (exploratory, logged 2026-11-28; Deviations in ANALYSIS_PLAN.md)
Same `rubric_soft` prompt, `{"effort": "medium"}` vs reasoning disabled. Paired bootstrap over 15 reviews x 10 seeds.

**GPT-5.6 Luna** (complete, 18,733 records, 0 errors, $4.62, ~99 reasoning tokens/record):
| | Abstract WSS@95 | Full-text WSS@95 |
|---|---|---|
| Exploration (4): off / on | 0.272 / 0.270 | 0.418 / 0.416 |
| Confirmation (11): off / on | 0.256 / 0.268 | 0.449 / 0.442 |
| Paired diff on - off, all 15 | +0.008 [-0.004, +0.021] | -0.006 [-0.021, +0.010] |
- Reviews better with reasoning: 8/15 (abstract), 7/15 (full text). No detectable effect on ranking.
- Decisions: 12.6% changed; include rate 35.1% -> 32.6%. At own cutoff, confirmation: recall 0.68 -> 0.69 abs / 0.84 -> 0.81 FT, specificity 0.74 -> 0.76 / 0.70 -> 0.71. Slightly more conservative, not more accurate.

**Inkling 2 Mini** (complete, 18,733 records, 0 errors, $2.62, ~363 reasoning tokens/record):
| | Abstract WSS@95 | Full-text WSS@95 |
|---|---|---|
| Exploration (4): off / on | 0.265 / 0.269 | 0.395 / 0.400 |
| Confirmation (11): off / on | 0.273 / 0.245 | 0.443 / 0.426 |
| Paired diff on - off, all 15 | -0.020 [-0.036, -0.005] | -0.011 [-0.029, +0.008] |
- Reviews better with reasoning: 5/15 (abstract), 6/15 (full text). Reasoning slightly *hurt* abstract ranking.
- Decisions: 16.4% changed; include rate 39.5% -> 27.6%. Confirmation at own cutoff: recall 0.75 -> 0.66 abs / 0.87 -> 0.81 FT, specificity 0.69 -> 0.79 / 0.65 -> 0.75. Trades recall for specificity: the wrong direction for screening.

**Summary:** reasoning cost $7.24 for both models and did not improve ranking (Luna: no change; Inkling: slightly worse). Both became stricter, losing recall. Not using reasoning in the main arm did not disadvantage the chat LLMs.

**Why reasoning didn't help (record-level look, 2026-11-28; same `rubric_soft` prompt in both runs, only the `reasoning` parameter differs):**

Includes whose decision flipped when reasoning was turned on (all 15 reviews, decision at score >= 4):

| | Abstract includes (2,399): newly excluded / newly included | Final includes (846): newly excluded / newly included |
|---|---|---|
| Luna | 161 / 127 | 45 / 24 |
| Inkling | 291 / 56 | 82 / 13 |

- Pattern: without reasoning, the model notes a possible problem but stays in the "can't judge" band (4–6, counted as include). With reasoning, it works through the criteria, finds a rule that fits, and commits to 2–3.
- Examples of final includes Inkling excluded once reasoning was on:

| Paper | Reasoning off | Reasoning on |
|---|---|---|
| CATIE protocol (12908658) | 8 | 3: "protocol/design paper… rather than a completed controlled trial" |
| Glimepiride dose-response trial (8842603) | 5 | 3: "dose-ranging… an excluded design" |
| HERS (9718051) | 7 | 3: "established coronary disease (a major intercurrent disease), which the review explicitly excludes" |
| UKPDS quality of life (10388978) | 5 | 3: "no specific drug is named" |

- **Key point (HERS):** the DERP exclusion criteria list "women with major intercurrent disease", and every HERS participant has coronary disease. The prompt allows a clear population mismatch to score 2–3 (only design, publication type, comparator, setting, duration and outcomes are protected), so the reasoning-on answer **followed the prompt and the written criteria**. The reviewers kept HERS anyway, probably for its harms data (thromboembolism, cardiovascular events).
- Reading: reasoning is more faithful to the written criteria and less aligned with what the reviewers actually decided. This is the same criteria-vs-practice gap as in the full-text diagnosis (section 1). It also suggests zero-label methods may be penalised against SVMs, which learn the reviewers' actual decisions from labels.
- The reasoning text itself isn't cached, only `reasoning_tokens` and the final one-sentence reason. Re-running 10–20 flipped records with the reasoning text returned would show the steps (costs a few cents).
- Dataset provenance (how PMIDs were matched, no published label audit) is in FOLLOW_UPS.md item 1.

## 6. Interpretation notes for the write-up
- WSS@95 "0.33" means: had you known exactly when to stop, you could have skipped about a third of records and still found 95% of includes. The skipped pile still holds 5% of includes (~1–2% of skipped records), and the stopping point is only known in hindsight. Not "safe excludes".
- Stopping rules are the unsolved part; without one, ranking gets relevant studies seen earlier but saves no hours.
- Message: use active learning; a cheap zero-label model is a good day-one ranking and a helpful extra input; validate on your own review type; never let a model exclude on its own.

## Source files
- Registered test / all methods: `outputs/zero_label/eval_summary_*.csv`, `eval_runs_*.csv` (`scripts/eval_zero_label.py`)
- Error analysis: `outputs/error_analysis/` (`scripts/error_analysis.py`)
- Human time: `outputs/human_time/` (`scripts/human_time.py`)
- Charts: `outputs/charts/learning_curve.png`, `cost_vs_work.png` (`scripts/make_charts.py`)
- Simulation: `outputs/simulation/` (`scripts/simulate_screening.py`); stopping rules (`scripts/stopping_rules.py`)
- Parked follow-ups: `FOLLOW_UPS.md`
