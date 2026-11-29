# AI-assisted abstract screening: a held-out evaluation

How much title/abstract screening work can large language models save **without any training labels**, compared with a supervised model trained on human decisions? And how much of that survives in a realistic workflow with a stopping rule?

Evaluated on the 15 drug-class systematic reviews of Cohen et al. (2006): 18,733 PubMed records with abstract-stage and final inclusion decisions.

Write-up: [`docs/index.html`](docs/index.html) (draft).

![Zero-label models vs an SVM trained on human labels](outputs/charts/learning_curve.png)

## Main results (11 held-out reviews)

- The two strongest zero-label models tested (both decision models) ranked abstracts about as well as a linear SVM trained on ~400 human decisions (WSS@95 0.31–0.33 vs 0.32), at ~US$0.05 per 1,000 abstracts.
- A claim fixed before testing (non-inferiority to an SVM trained on 200 labels) **held for abstract-stage decisions and failed for final decisions**.
- Used as include/exclude classifiers, models recalled only 48–79% of included studies: rank, don't decide.
- In a simulated workflow, the statistical stopping rule of Callaghan & Müller-Hansen (2020) reached 95% recall in 14/15 reviews but saved 16% of screening (ideal stop: 37%).
- Reasoning mode did not improve ranking and lowered recall.
- Some benchmark "includes" appear to be citation-matching errors; a blinded audit is in progress.

Details: [`RESULTS_zero_label.md`](RESULTS_zero_label.md). Analysis plan with a dated log of every deviation: [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md). Open items: [`FOLLOW_UPS.md`](FOLLOW_UPS.md).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | All code (see below) |
| `data/criteria_derp/` | Eligibility criteria written from the published DERP reports, used in every prompt |
| `data/llm/` | Cached model outputs (scores, decisions, one-sentence reasons, token use, cost) for every zero-label run, so results can be re-evaluated without API calls |
| `outputs/` | Result tables and charts |
| `docs/` | Blog write-up (HTML) |

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

1. **Data.** Download `epc-ir.clean.tsv` from Cohen's [dataset page](https://dmice.ohsu.edu/cohenaa/systematic-drug-class-review-data.html) into `data/cohen/`, then fetch titles and abstracts from PubMed: `.venv/bin/python scripts/fetch_pubmed.py`.
2. **Embeddings** (needs `OPENROUTER_API_KEY` in `.env`): `.venv/bin/python scripts/embed.py qwen3-8b`.
3. **Supervised baseline:** `.venv/bin/python scripts/svm_screening.py qwen3-8b` (also `tfidf`, other embeddings, `--clf lr|rf`).
4. **Zero-label runs:** BM25 via `scripts/features.py`; LLMs via `scripts/llm_screen.py <model> --prompt rubric_soft` (cached outputs are already in `data/llm/`, so this step can be skipped).
5. **Evaluation:** `.venv/bin/python scripts/eval_zero_label.py` (4 development reviews) and `--reviews <11 held-out reviews>`.
6. **Exploratory analyses:** `simulate_screening.py`, `stopping_rules.py`, `error_analysis.py`, `human_time.py`, `make_charts.py`, `label_audit.py`.

Run scripts from the repository root. Full API cost of the main study was about US$27.

## Notes

- Not included: the Cohen data and PubMed text (download as above), the DERP report PDFs, embeddings, and the criteria used by Aigner et al. for one comparison arm (their repository has no licence).
- Model names refer to the versions available through OpenRouter in November 2026; results will date as models change.
- Exploratory analyses are labelled as such; only the held-out test in `ANALYSIS_PLAN.md` was specified in advance.

## References

- Cohen AM, Hersh WR, Peterson K, Yen PY. Reducing workload in systematic review preparation using automated citation classification. *JAMIA* 2006;13:206–219.
- Callaghan MW, Müller-Hansen F. Statistical stopping criteria for automated screening in systematic reviews. *Systematic Reviews* 2020;9:273.

## Licence

Code: MIT (see `LICENSE`). Data sources keep their own terms: Cohen et al. (2006) labels, PubMed records and the DERP reports are not redistributed here.
