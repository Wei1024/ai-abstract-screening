"""Zero-shot LLM title/abstract screening of 4 Cohen (2006) reviews through OpenRouter.

Every record in ADHD, AtypicalAntipsychotics, CalciumChannelBlockers and OralHypoglycemics is screened
against the review's eligibility criteria: by default our own summaries of the DERP report versions
that match Cohen's data (data/criteria_derp/), or Aigner et al.'s criteria (data/criteria/, --criteria aigner). Results are scored later on the same 30% test splits the SVMs use.

Decision models (jev-1.14, ms-decision-1.1, clef-flash, liquid-d1.2) get one yes/no question with the same
screening rules as "rubric_soft" and return P(eligible); their cache files use the prompt name "decision".

Prompts (scores let LLMs rank records, so they get WSS@95 like the SVMs):
- "rubric" (default): screening rules plus an anchored 0-10 scale with five Likert-style bands.
- "likert": the same rules with five labels only (strongly exclude ... strongly include).
- "simple": the first prompt, a bare 0-10 score with no rubric; kept to measure what the rubric adds.
- "aigner": Aigner et al.'s exact prompt (include/exclude + one sentence), for replicating their study.

Results are cached per (model, prompt, criteria) in data/llm/<name>__<prompt>__<criteria>.jsonl, one line per record, so runs
resume and never pay twice for the same record.

Run from ta-screening/:
  .venv/bin/python scripts/llm_screen.py inkling-2-mini --pilot 50 --env-file path/to/.env
  .venv/bin/python scripts/llm_screen.py llama-3.1-8b --prompt aigner --env-file ...
"""
import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from embed import load_key

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cohen/cohen_text.parquet"
# "derp": our own summaries of the DERP report versions that match Cohen's data (see data/criteria_derp headers).
# "aigner": Aigner et al.'s criteria, which come from later report updates; kept to replicate their study.
CRITERIA = {"derp": ROOT / "data/criteria_derp", "aigner": ROOT / "data/criteria"}
OUT = ROOT / "data/llm"
URL = "https://openrouter.ai/api/v1/chat/completions"

# Each model is pinned to one provider endpoint: OpenRouter otherwise spreads requests across providers
# with different quantisation, and in the pilot two small Inkling hosts returned empty or broken replies.
# Reasoning is off where the endpoint allows it; Gemini 4 Neon requires reasoning, so it gets the minimum.
MODELS = {  # name -> (model id, provider endpoint tag, reasoning setting)
    # Only fp4 endpoints exist. DeepInfra refused every request (HTTP 429) under parallel load; PrimeIntellect did not.
    "inkling-2-mini": ("thinkingmachines/inkling-2-mini", "primeintellect/fp4", {"enabled": False}),
    "qwen3.8-27b": ("qwen/qwen3.8-27b", "deepinfra/fp8", {"enabled": False}),
    "llama-3.1-8b": ("meta-llama/llama-3.1-8b-instruct", "coreweave/bf16", {"enabled": False}),  # 16-bit, as Aigner et al. ran it
    "gemini-4-neon": ("google/gemini-4-neon", "google-ai-studio/flex", {"effort": "minimal"}),  # flex = half-price batch tier
    "gpt-5.6-luna": ("openai/gpt-5.6-luna", "openai/flex", {"enabled": False}),  # OpenAI's cheap tier; flex = half price
    # Added 2026-11-28 (exploratory): same model with reasoning on at the default effort, to test whether
    # reasoning changes the conclusions. Separate name so its cache never mixes with the reasoning-off run.
    "gpt-5.6-luna-reasoning": ("openai/gpt-5.6-luna", "openai/flex", {"effort": "medium"}),
    "qwen3.8-27b-reasoning": ("qwen/qwen3.8-27b", "deepinfra/fp8", {"effort": "medium"}),
    "inkling-2-mini-reasoning": ("thinkingmachines/inkling-2-mini", "primeintellect/fp4", {"effort": "medium"}),
}
# Decision models answer typed questions with probabilities instead of text, through OpenRouter's (alpha)
# Decisions API. A "noul" question returns P(true), a continuous score that ranks records without ties.
DECISION_URL = "https://openrouter.ai/api/alpha/decisions"
DECISION_MODELS = {  # name -> (model id, provider pin); all pinned to the model's own vendor
    "jev-1.14": ("typesafe/jev-1.14", "typesafe"),
    "ms-decision-1.1": ("microsoft/microsoft-decision-1.1", "azure"),
    "clef-flash": ("cloudflare/clef-flash", "cloudflare"),  # open weights; unpinned it was spread over 3 hosts
    "liquid-d1.2": ("liquid/d1.2", "liquid"),
}

REVIEWS = {  # Cohen review -> (criteria file, topic line from the DERP report title)
    "ADHD": ("adhd", "Pharmacologic treatments for attention deficit hyperactivity disorder (ADHD)"),
    "AtypicalAntipsychotics": ("atypical_antipsychotics", "Atypical antipsychotic drugs"),
    "CalciumChannelBlockers": ("calcium_channel_blockers", "Calcium channel blockers"),
    "OralHypoglycemics": ("oral_hypoglycemics", "Oral hypoglycemics (sulfonylureas and short-acting secretagogues) for type 2 diabetes"),
    # confirmation set (see ANALYSIS_PLAN.md)
    "ACEInhibitors": ("ace_inhibitors", "Angiotensin converting enzyme (ACE) inhibitors"),
    "Antihistamines": ("antihistamines", "Second-generation (newer) antihistamines"),
    "BetaBlockers": ("beta_blockers", "Beta blockers"),
    "Estrogens": ("estrogens", "Estrogens for menopausal women"),
    "NSAIDS": ("nsaids", "COX-2 inhibitors and NSAIDs"),
    "Opiods": ("opioids", "Long-acting opioid analgesics for chronic non-cancer pain"),
    "ProtonPumpInhibitors": ("proton_pump_inhibitors", "Proton pump inhibitors"),
    "SkeletalMuscleRelaxants": ("skeletal_muscle_relaxants", "Skeletal muscle relaxants"),
    "Statins": ("statins", "HMG-CoA reductase inhibitors (statins)"),
    "Triptans": ("triptans", "Triptans for migraine"),
    "UrinaryIncontinence": ("urinary_incontinence", "Drugs for overactive bladder and urge urinary incontinence"),
}
EXPLORATION = ["ADHD", "AtypicalAntipsychotics", "CalciumChannelBlockers", "OralHypoglycemics"]

INTRO = (
    "You are a researcher screening titles and abstracts of scientific papers for a systematic review of "
    "drug effectiveness. Use only the title and abstract, and the eligibility criteria provided. This is the "
    "title/abstract stage: an article should be included if it plausibly meets the criteria, and excluded "
    "only if the title or abstract shows it does not.\n\n"
)
# Shared by the "rubric" and "likert" prompts. Follows standard title/abstract screening practice: topic,
# population, intervention and design are checkable from an abstract; outcomes often are not, so they are
# never a reason to exclude; study quality cannot be judged from an abstract.
RULES = (
    "Judge the article in this order:\n"
    "1. Topic: is it about this review's condition and drug class? A different condition or drug class, or "
    "basic science (animal or laboratory studies), is off topic.\n"
    "2. Population: does it study the population in the criteria?\n"
    "3. Intervention: does it study at least one of the listed drugs?\n"
    "4. Publication type and design: is it a design this review's criteria allow? Systematic reviews count only "
    "if the criteria list them. Narrative (non-systematic) reviews, editorials, commentaries, letters and case "
    "reports are not eligible.\n"
    "5. Comparator, setting and duration: count these against the article only if clearly ineligible.\n"
    "6. Outcomes: abstracts often leave outcomes out, so never exclude because outcomes are not mentioned; count "
    "them against the article only if it clearly reports nothing relevant.\n"
    "General rules: missing information is not a reason to exclude; if something is unclear, treat it as "
    "unclear rather than ineligible. Ignore study quality, which cannot be judged from an abstract.\n\n"
)
SIMPLE_SYSTEM = INTRO + (  # first prompt, no rubric; kept to measure what the rubric adds
    "Reply with JSON only, in exactly this form:\n"
    '{"score": <integer 0-10>, "decision": "include" or "exclude", "reason": "<one short sentence>"}\n'
    "score: how likely the article meets the eligibility criteria (0 = certainly not, 10 = certainly yes)."
)
LIKERT_LABELS = ["strongly exclude", "likely exclude", "can't judge from abstract", "likely include", "strongly include"]
RUBRIC_SYSTEM = INTRO + RULES + (
    "Then score it on this scale:\n"
    "0-1 strongly exclude: off topic (a different condition or drug class, or basic science).\n"
    "2-3 likely exclude: on topic, but clearly the wrong population, none of the listed drugs, or a publication "
    "type or design the criteria do not allow.\n"
    "4-6 can't judge from abstract: population and drug fit, but the design, comparator or setting is unclear.\n"
    "7-8 likely include: population, drug and an eligible design fit; outcomes not stated or only partly matching.\n"
    "9-10 strongly include: clearly meets the criteria - population, a listed drug, a design the criteria list, "
    "and relevant outcomes.\n\n"
    "Reply with JSON only, in exactly this form:\n"
    '{"label": "<strongly exclude | likely exclude | can\'t judge from abstract | likely include | strongly include>", '
    '"score": <integer 0-10 within that label\'s band>, "reason": "<one short sentence>"}'
)
LIKERT_SYSTEM = INTRO + RULES + (
    "Then choose one label:\n"
    "strongly exclude: off topic (a different condition or drug class, or basic science).\n"
    "likely exclude: on topic, but clearly the wrong population, none of the listed drugs, or a publication type "
    "or design the criteria do not allow.\n"
    "can't judge from abstract: population and drug fit, but the design, comparator or setting is unclear.\n"
    "likely include: population, drug and an eligible design fit; outcomes not stated or only partly matching.\n"
    "strongly include: clearly meets the criteria - population, a listed drug, a design the criteria list, and "
    "relevant outcomes.\n\n"
    "Reply with JSON only, in exactly this form:\n"
    '{"label": "<one of the five labels above>", "reason": "<one short sentence>"}'
)
# Softened rubric. In the first rubric pilot the small models used "likely exclude" as a licence to apply
# design/population details literally, rejecting papers the review went on to include. Here only a clear topic,
# population or drug mismatch, or a non-research item, scores below 4; every other concern caps at "can't judge".
# Kept generic on purpose: no review-specific hints derived from the pilot's labelled records.
RULES_SOFT = (
    "Judge the article in this order:\n"
    "1. Topic: is it about this review's condition and drug class? A different condition or drug class, or "
    "basic science (animal or laboratory studies), is off topic.\n"
    "2. Population and intervention: does it study the review's population and at least one listed drug? Read "
    "these generously, as a human screener would: closely related or overlapping patient groups, and studies "
    "where a listed drug is one of the arms, count as possibly eligible.\n"
    "3. Everything else - study design, publication type, comparator, setting, duration and outcomes - is "
    "checked later at full text. At this stage these concerns can make an article uncertain, but never a reason "
    "to exclude it, unless it is clearly not a research report (an editorial, letter, commentary or news item).\n"
    "Missing information is not a reason to exclude. Ignore study quality.\n\n"
)
RUBRIC_SOFT_SYSTEM = INTRO + RULES_SOFT + (
    "Then score it on this scale:\n"
    "0-1 strongly exclude: off topic (a different condition or drug class, or basic science).\n"
    "2-3 likely exclude: on topic, but clearly not the review's population, none of the listed drugs, or clearly "
    "not a research report (editorial, letter, commentary, news).\n"
    "4-6 can't judge from abstract: population and drug possibly fit, but the design, publication type, "
    "comparator, setting, duration or outcomes may not fit or are unclear.\n"
    "7-8 likely include: population and drug fit, and the design looks eligible under the criteria.\n"
    "9-10 strongly include: clearly meets the criteria - population, a listed drug, an eligible design, and "
    "relevant outcomes.\n\n"
    "Reply with JSON only, in exactly this form:\n"
    '{"label": "<strongly exclude | likely exclude | can\'t judge from abstract | likely include | strongly include>", '
    '"score": <integer 0-10 within that label\'s band>, "reason": "<one short sentence>"}'
)
SYSTEMS = {"simple": SIMPLE_SYSTEM, "rubric": RUBRIC_SYSTEM, "rubric_soft": RUBRIC_SOFT_SYSTEM, "likert": LIKERT_SYSTEM}
INCLUDE_FROM_SCORE = 4  # rubric: "can't judge" (4-6) and above are included, as at a human title/abstract stage
AIGNER_SYSTEM = (  # verbatim from Aigner et al.'s classify.py
    "You are a researcher rigorously screening titles and abstracts of scientific papers for inclusion or "
    "exclusion in a review paper. Use the criteria below to inform your decision. If any exclusion criteria "
    "are met or not all inclusion criteria are met, exclude the article. If all inclusion criteria are met, "
    "include the article. Type “include” or “exclude” to indicate your decision. Briefly explain your "
    "decision in one short sentence. Use the format<decision>;<explanation>. Do not type anything else. "
)


def read_criteria(source, name):
    lines = (CRITERIA[source] / f"{name}.txt").read_text().splitlines()
    text = "\n".join(l for l in lines if not l.startswith("#"))  # drop source/citation comments
    inc, _, exc = text.partition("Exclusion:")
    return inc.replace("Inclusion:", "").strip(), exc.strip() or "None specified."


def build_messages(prompt, topic, inclusion, exclusion, title, abstract):
    if prompt == "aigner":
        user = f"title: {title}\n\nabstract: {abstract}\n\ninclusion: {inclusion}\n\nexclusion: {exclusion}"
        return [{"role": "system", "content": AIGNER_SYSTEM}, {"role": "user", "content": user}]
    user = (f"Review topic: {topic}\n\nInclusion criteria: {inclusion}\n\nExclusion criteria: {exclusion}\n\n"
            f"Title: {title}\n\nAbstract: {abstract or '(no abstract available)'}")
    return [{"role": "system", "content": SYSTEMS[prompt]}, {"role": "user", "content": user}]


def parse(prompt, text):
    """Return (score, decision, label) from a model reply.

    simple: score and decision as the model gave them. rubric: decision derived from the score (>= 4 includes),
    so the two cannot disagree. likert: score is the label's position 0-4; "can't judge" and above include.
    aigner: decision only.
    """
    text = (text or "").strip()
    if prompt == "aigner":
        head = text.split(";", 1)[0].lower()
        return None, ("include" if "include" in head else "exclude" if "exclude" in head else None), None
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:
        obj = {}
    label = str(obj.get("label", "")).lower().replace("’", "'").strip() or None
    if prompt == "likert":
        score = LIKERT_LABELS.index(label) if label in LIKERT_LABELS else None
        return score, None if score is None else ("include" if score >= 2 else "exclude"), label
    try:
        score = int(obj["score"])
    except (KeyError, ValueError, TypeError):
        return None, None, label
    if prompt in ("rubric", "rubric_soft"):
        return score, "include" if score >= INCLUDE_FROM_SCORE else "exclude", label
    decision = str(obj.get("decision", "")).lower()
    return score, decision if decision in ("include", "exclude") else None, label


def call(model, messages, key):
    model_id, provider, reasoning = MODELS[model]
    body = {"model": model_id, "messages": messages, "temperature": 0,
            "max_tokens": 300 if reasoning.get("enabled") is False else 4000,  # leave room for thinking tokens
            "reasoning": reasoning, "usage": {"include": True},
            "provider": {"order": [provider], "allow_fallbacks": False}}
    for attempt in range(8):  # providers rate-limit in bursts; wait up to ~10 min in total
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            j = r.json()
            if "choices" not in j:
                raise RuntimeError(str(j.get("error", j))[:200])
            return j
        except Exception as e:  # rate limits and provider hiccups; back off and retry
            if attempt == 7:
                return {"error": repr(e)}
            time.sleep(min(5 * 2 ** attempt, 180))


def decision_question(topic, inclusion, exclusion):
    """One yes/no screening question, using the same screening rules as the softened LLM rubric."""
    return {"eligible": {
        "type": "noul",
        "instructions": (f"Title/abstract screening for a systematic review: {topic}. Could this article meet the "
                         f"eligibility criteria below?\n\n{RULES_SOFT}Inclusion criteria: {inclusion}\n\n"
                         f"Exclusion criteria: {exclusion}"),
        "criteria": {"true": "Plausibly meets the eligibility criteria, or it is unclear from the abstract (include)",
                     "false": "Clearly does not meet them: off topic, wrong population, none of the listed drugs, "
                              "or not a research report (exclude)"}}}


def call_decision(model, state, questions, key):
    model_id, provider = DECISION_MODELS[model]
    body = {"model": model_id, "state": state, "questions": questions,
            "provider": {"order": [provider], "allow_fallbacks": False}}
    for attempt in range(8):
        try:
            r = requests.post(DECISION_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            j = r.json()
            if "answers" not in j:
                raise RuntimeError(str(j.get("error", j))[:200])
            return j
        except Exception as e:  # rate limits and provider hiccups; back off and retry
            if attempt == 7:
                return {"error": repr(e)}
            time.sleep(min(5 * 2 ** attempt, 180))


def pilot_sample(df, n, seed):
    """A few records per review, a third of them abstract-stage includes so both classes show up.

    Pilot samples are a development set used to design prompts, so each seed draws only records that no
    earlier seed drew, and every pilot record is listed in data/llm/dev_records.csv for exclusion from the
    final evaluation.
    """
    per = max(1, n // len(REVIEWS))
    taken = set()
    for s in range(seed + 1):
        pool = df[[k not in taken for k in zip(df.review, df.pmid)]]
        picks = []
        for _, g in pool.groupby("review"):
            k = min(per // 3, (g.abstract_label == "I").sum())
            picks += [g[g.abstract_label == "I"].sample(k, random_state=s), g[g.abstract_label != "I"].sample(per - k, random_state=s)]
        sample = pd.concat(picks)
        taken |= set(zip(sample.review, sample.pmid))
        dev = OUT / "dev_records.csv"
        old = pd.read_csv(dev, dtype=str) if dev.exists() else pd.DataFrame(columns=["review", "pmid", "pilot_seed"])
        new = sample[["review", "pmid"]].assign(pilot_seed=str(s))
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat([old, new]).drop_duplicates(["review", "pmid"]).to_csv(dev, index=False)
    return sample.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=[*MODELS, *DECISION_MODELS])
    ap.add_argument("--prompt", choices=[*SYSTEMS, "aigner"], default="rubric")
    ap.add_argument("--criteria", choices=list(CRITERIA), default="derp")
    ap.add_argument("--pilot", type=int, help="screen only this many records (stratified sample) to check cost")
    ap.add_argument("--pilot-seed", type=int, default=0, help="which pilot sample; each seed draws records no earlier seed drew")
    ap.add_argument("--sample", type=int, help="screen a random sample of this many records (seed 0) to price a run; "
                    "unlike --pilot, not a development set: results stay in the cache and count in the full run")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reviews", nargs="+", choices=list(REVIEWS), help="reviews to screen (default: the 4 exploration reviews)")
    ap.add_argument("--env-file")
    args = ap.parse_args()
    key = load_key(args.env_file)
    if args.model in DECISION_MODELS:
        args.prompt = "decision"  # decision models take a typed question, not a chat prompt

    df = pd.read_parquet(DATA)
    df = df[df.review.isin(args.reviews or EXPLORATION)].reset_index(drop=True)
    if args.pilot:
        df = pilot_sample(df, args.pilot, args.pilot_seed)
    elif args.sample:
        df = df.sample(args.sample, random_state=0).reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"{args.model}__{args.prompt}__{args.criteria}.jsonl"
    done = set()
    if cache.exists():
        done = {(r["review"], r["pmid"]) for r in map(json.loads, cache.read_text().splitlines()) if "error" not in r}
    todo = [row for row in df.itertuples() if (row.review, row.pmid) not in done]
    print(f"{args.model} [{args.prompt}, {args.criteria} criteria]: {len(df)} records, {len(todo)} to screen")

    crit = {rev: read_criteria(args.criteria, REVIEWS[rev][0]) for rev in df.review.unique()}  # only reviews being screened
    lock = threading.Lock()

    def work(row):
        inc, exc = crit[row.review]
        rec = {"review": row.review, "pmid": row.pmid}
        if args.model in DECISION_MODELS:
            state = f"Title: {row.title}\n\nAbstract: {row.abstract or '(no abstract available)'}"
            j = call_decision(args.model, state, decision_question(REVIEWS[row.review][1], inc, exc), key)
            if "error" in j:
                return {**rec, "error": j["error"]}
            ans, u = j["answers"].get("eligible", {}), j.get("usage", {})
            p = ans.get("noul")
            return {**rec, "score": p, "decision": None if p is None else ("include" if p >= 0.5 else "exclude"),
                    "label": ans.get("type"), "raw": json.dumps(ans), "provider": j.get("provider"),
                    "prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens"),
                    "reasoning_tokens": None, "cost": u.get("cost")}
        msgs = build_messages(args.prompt, REVIEWS[row.review][1], inc, exc, row.title, row.abstract)
        j = call(args.model, msgs, key)
        if "error" in j:
            return {**rec, "error": j["error"]}
        text = j["choices"][0]["message"].get("content") or ""
        score, decision, label = parse(args.prompt, text)
        u = j.get("usage", {})
        return {**rec, "score": score, "decision": decision, "label": label, "raw": text, "provider": j.get("provider"),
                "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "cost": u.get("cost")}

    with cache.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, fut in enumerate(as_completed([pool.submit(work, r) for r in todo]), 1):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}")

    res = pd.DataFrame(map(json.loads, cache.read_text().splitlines()))
    res = res.merge(df[["review", "pmid"]], on=["review", "pmid"])  # just this run's records
    ok = res[res.get("error").isna()] if "error" in res else res
    print(f"\nrecords: {len(res)}, errors: {len(res) - len(ok)}, unparsed: {ok.decision.isna().sum()}")
    if len(ok):
        print(f"providers: {ok.provider.value_counts().to_dict()}")
        print(f"tokens/record: in {ok.prompt_tokens.mean():.0f}, out {ok.completion_tokens.mean():.0f}, "
              f"reasoning {ok.reasoning_tokens.fillna(0).mean():.0f}")
        per = ok.cost.mean()
        n_all = len(pd.read_parquet(DATA).query("review in @REVIEWS"))
        print(f"cost: ${ok.cost.sum():.4f} for {len(ok)} records = ${per:.6f}/record -> ~${per * n_all:.2f} for all {n_all}")
        print(f"decisions: {ok.decision.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
