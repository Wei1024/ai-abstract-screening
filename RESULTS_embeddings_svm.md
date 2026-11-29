# Embeddings + SVM vs TF-IDF + SVM on Cohen (2006)

Reproduce (from `ta-screening/`):
```
.venv/bin/python scripts/embed.py pubmedbert        # local, ~25 min on an M4
.venv/bin/python scripts/embed.py qwen3-0.6b        # local, ~2 h 15 min on an M4
.venv/bin/python scripts/embed.py qwen3-8b --env-file <.env with OPENROUTER_API_KEY>        # ~$0.05
.venv/bin/python scripts/embed.py openai-3-large --env-file <...>                           # ~$0.70
.venv/bin/python scripts/svm_screening.py <tfidf | pubmedbert | qwen3-0.6b | qwen3-8b | openai-3-large>
.venv/bin/python scripts/compare_features.py        # tables below; also outputs/feature_comparison.{csv,txt}
```

## Setup
Same protocol as the TF-IDF baseline (`RESULTS_baseline_tfidf_svm.md`): 15 Cohen reviews, 10 seeds, stratified 30% test set, label budgets of 50 / 100 / 200 / 400 / all of the remaining 70%, `LinearSVC(class_weight="balanced", C=1, random_state=0)`, no tuning. Splits and budgets depend only on the seed and labels, so every feature set is trained and tested on identical records.

| Features | Model | Where it ran | Dim |
|---|---|---|---|
| TF-IDF | unigrams + bigrams | laptop | sparse |
| PubMedBERT | `NeuML/pubmedbert-base-embeddings` | laptop (Apple GPU) | 768 |
| Qwen3-0.6B | `Qwen/Qwen3-Embedding-0.6B` | laptop (Apple GPU) | 1024 |
| Qwen3-8B | `qwen/qwen3-embedding-8b` via OpenRouter, pinned to Nebius | API | 4096 |
| OpenAI 3-large | `openai/text-embedding-3-large` via OpenRouter, pinned to OpenAI | API | 3072 |

Input text is `title. abstract` (title only when there is no abstract), no instruction prefix, L2-normalised.

API models are pinned to one provider: OpenRouter otherwise routes batches to any provider, and for Qwen3-8B DeepInfra's vectors differ from Nebius/SiliconFlow (cosine ~0.997 vs ~0.9999 between the latter two).

## Results: WSS@95 (mean over 15 reviews × 10 seeds)

**Abstract-stage labels**

| Labels | 50 | 100 | 200 | 400 | all (70%) |
|---|---|---|---|---|---|
| TF-IDF | 0.157 | 0.204 | 0.247 | 0.272 | 0.297 |
| PubMedBERT | 0.202 | 0.223 | 0.244 | 0.274 | 0.298 |
| Qwen3-0.6B | 0.184 | 0.243 | 0.251 | 0.273 | 0.296 |
| OpenAI 3-large | 0.229 | 0.258 | 0.263 | 0.310 | 0.327 |
| **Qwen3-8B** | **0.240** | **0.270** | **0.292** | **0.315** | **0.334** |

Reviews (of 15) where the embedding beats TF-IDF on WSS@95: Qwen3-8B 14 / 14 / 12 / 12 / 13; OpenAI 13 / 14 / 8 / 11 / 11; PubMedBERT 13 / 9 / 5 / 7 / 8; Qwen3-0.6B 10 / 12 / 7 / 7 / 9.

**Full-text labels**

| Labels | 50 | 100 | 200 | 400 | all (70%) |
|---|---|---|---|---|---|
| TF-IDF | 0.285 | 0.305 | 0.364 | 0.407 | 0.473 |
| PubMedBERT | 0.338 | 0.357 | 0.411 | 0.446 | 0.487 |
| Qwen3-0.6B | 0.337 | 0.355 | 0.398 | 0.438 | 0.484 |
| OpenAI 3-large | 0.353 | 0.370 | 0.410 | 0.459 | 0.501 |
| **Qwen3-8B** | **0.389** | **0.412** | **0.455** | **0.484** | **0.511** |

TNR@95 and AUC show the same ordering (`outputs/feature_comparison.txt`).

## Takeaways
1. **Embeddings help most when labels are scarce.** At 50 labels the best embedding saves 24% of screening vs 16% for TF-IDF (abstract labels). By 400+ labels TF-IDF catches up with the small embeddings.
2. **Bigger, general-purpose embedding models win.** Qwen3-8B leads at every budget and beats TF-IDF on 12–14 of 15 reviews. OpenAI 3-large is second. Being biomedical (PubMedBERT) did not beat a strong general model. This matches Pytlak et al. (arXiv 2611.15798), where Qwen3-8B was also the best base representation on the same reviews.
3. **Gains are modest in absolute terms:** +2 to +8 WSS@95 points over TF-IDF, consistent with the literature.
4. **Cost is negligible for the API models** (~$0.75 for both). The local 0.6B model was the slowest and no better than PubMedBERT.
5. **The bar for a zero-label LLM** is roughly the best SVM at 50 labels: ~0.24 WSS@95 on abstract-stage labels (~0.39 on full-text labels). These figures are means over all 15 reviews; the LLM arm covers 4 reviews, so it will be compared with the SVMs on those same 4.

## Notes
- Qwen3-8B hit Nebius rate limits (HTTP 429) twice; the script resumes from saved batches and now waits up to ~10 min and paces batches by 3 s. All batches were served by Nebius.
- Small reviews (e.g. Skeletal Muscle Relaxants, ~3 test includes) make per-review WSS noisy; the means and win counts are more reliable than any single review.
