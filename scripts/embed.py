"""Embed every unique Cohen record (title + abstract) with one embedding model and cache the result.

Writes data/embeddings/<name>.npy (float32, L2-normalised, one row per PMID) and <name>.pmids.txt.
Resumable for API models: finished batches are kept in data/embeddings/<name>.partial.npz.

Run from ta-screening/:
  .venv/bin/python scripts/embed.py pubmedbert          # local, sentence-transformers on Apple GPU (MPS)
  .venv/bin/python scripts/embed.py qwen3-8b            # OpenRouter; needs OPENROUTER_API_KEY
  .venv/bin/python scripts/embed.py qwen3-8b --env-file path/to/.env
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cohen/cohen_text.parquet"
OUT = ROOT / "data/embeddings"
OPENROUTER = "https://openrouter.ai/api/v1/embeddings"

# name -> (backend, model id, max tokens, OpenRouter provider). Documents are embedded without an
# instruction prefix: Qwen3-Embedding only prefixes queries, and we use the vectors as classifier
# features, not for search.
# API models are pinned to one provider: OpenRouter otherwise routes batches to whichever is free, and
# for Qwen3-8B DeepInfra's vectors differ from Nebius/SiliconFlow (cosine ~0.997 vs ~0.9999 between the
# latter two), so mixing providers would add noise. Nebius matches the apparent full-precision version.
MODELS = {
    "pubmedbert": ("local", "NeuML/pubmedbert-base-embeddings", 512, None),
    "qwen3-0.6b": ("local", "Qwen/Qwen3-Embedding-0.6B", 1024, None),
    "qwen3-8b": ("openrouter", "qwen/qwen3-embedding-8b", None, "nebius"),
    "openai-3-large": ("openrouter", "openai/text-embedding-3-large", None, "openai"),
}


def load_key(env_file):
    if key := os.environ.get("OPENROUTER_API_KEY"):
        return key
    for path in filter(None, [env_file, ROOT / ".env"]):
        path = Path(path)
        if path.exists():
            for line in path.read_text().splitlines():
                name, _, value = line.partition("=")
                if name.strip() == "OPENROUTER_API_KEY" and value.strip():
                    return value.strip().strip("'\"")
    raise SystemExit("OPENROUTER_API_KEY not found: set it, add it to ta-screening/.env, or pass --env-file")


def embed_local(model_id, max_len, texts):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, device="mps")
    model.max_seq_length = max_len
    return model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)


def embed_openrouter(model_id, provider, texts, key, partial, batch=100):
    done = dict(np.load(partial)) if partial.exists() else {}
    headers = {"Authorization": f"Bearer {key}"}
    for i in range(0, len(texts), batch):
        if str(i) in done:
            continue
        for attempt in range(8):  # up to ~10 min of waiting: pinned providers rate-limit (HTTP 429) in bursts
            try:
                r = requests.post(OPENROUTER, headers=headers, timeout=120,
                                  json={"model": model_id, "input": texts[i:i + batch],
                                        "provider": {"order": [provider], "allow_fallbacks": False}})
                r.raise_for_status()
                served = r.json().get("provider", "")
                if served.lower() != provider:
                    raise RuntimeError(f"served by {served!r}, expected {provider!r}")
                rows = sorted(r.json()["data"], key=lambda d: d["index"])
                done[str(i)] = np.array([d["embedding"] for d in rows], dtype=np.float32)
                break
            except Exception as e:  # rate limits and provider hiccups; back off and retry
                print(f"  batch {i}: {e!r}; retry {attempt + 1}")
                time.sleep(min(5 * 2 ** attempt, 180))
        else:
            raise RuntimeError(f"batch {i} failed")
        np.savez(partial, **done)
        print(f"  {min(i + batch, len(texts))}/{len(texts)}")
        time.sleep(3)  # pacing: Nebius throttled sustained back-to-back batches for 10+ minutes
    vecs = np.concatenate([done[str(i)] for i in range(0, len(texts), batch)])
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--env-file", help="a .env file holding OPENROUTER_API_KEY")
    args = ap.parse_args()
    backend, model_id, max_len, provider = MODELS[args.model]

    docs = pd.read_parquet(DATA).drop_duplicates("pmid").sort_values("pmid")
    # Records without an abstract keep their title; the few with neither get a placeholder.
    texts = [(f"{t}. {a}" if a else t).strip() or "(no title or abstract)"
             for t, a in zip(docs.title.fillna(""), docs.abstract.fillna(""))]
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if backend == "local":
        vecs = embed_local(model_id, max_len, texts)
    else:
        vecs = embed_openrouter(model_id, provider, texts, load_key(args.env_file), OUT / f"{args.model}.partial.npz")
    np.save(OUT / f"{args.model}.npy", vecs.astype(np.float32))
    (OUT / f"{args.model}.pmids.txt").write_text("\n".join(docs.pmid))
    (OUT / f"{args.model}.partial.npz").unlink(missing_ok=True)
    print(f"{args.model}: {vecs.shape} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
