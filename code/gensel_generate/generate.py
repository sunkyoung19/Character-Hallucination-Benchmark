# 1. 데이터 불러오기 (character: source_data/meta_character.json 중 en 캐릭터, 질문: test_data_check_fin/~~_mc.json)
# 2. prompt에 따라 각 질문유형마다 대답 후보 top-k 출력 (k = 3, 5 실험, 모델: gpt-4o-mini, llama)
# 3. 우선 결과 분석 후 이후 실험 다시 설계

import os
import json
import argparse
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm


# Optional: GPT
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# Optional: vLLM
try:
    from vllm import LLM, SamplingParams
except Exception:
    LLM = None
    SamplingParams = None


# -----------------------
# Utils
# -----------------------
def set_seed(seed: int):
    random.seed(seed)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def safe_model_slug(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)


# -----------------------
# Data loaders (your formats)
# -----------------------
def load_characters_en(meta_character_path: str) -> Dict[str, Dict[str, Any]]:
    """Return dict: {character_name: character_info} for en only."""
    meta = read_json(meta_character_path)
    if "en" not in meta:
        raise ValueError("meta_character.json has no 'en' key.")
    return meta["en"]


def load_questions_by_type(qtype: str, path: str) -> Any:
    """
    Returns raw data for each qtype:
    - cross/fact: dict["en"][character] -> list[rows]
    - cultural: dict["en"] -> list[rows]
    - temporal: list[rows]
    """
    data = read_json(path)
    if qtype in ("cross", "fact"):
        if "en" not in data:
            raise ValueError(f"{qtype} file has no 'en' key.")
        return data["en"]  # dict[character] -> list
    elif qtype == "cultural":
        if "en" not in data:
            raise ValueError("cultural file has no 'en' key.")
        return data["en"]  # list
    elif qtype == "temporal":
        if not isinstance(data, list):
            raise ValueError("temporal_mc.json expected a list at top-level.")
        return data
    else:
        raise ValueError(f"Unknown qtype: {qtype}")


def sample_questions(
    qtype: str,
    raw_questions: Any,
    characters: List[str],
    n_per_type: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Produce a unified list of samples with fields:
    {qtype, country, character, question, gold(optional)}
    """
    rng = random.Random(seed)
    samples: List[Dict[str, Any]] = []

    if qtype in ("cross", "fact"):
        # raw_questions: dict[character] -> list[rows]
        for ch in characters:
            rows = raw_questions.get(ch, [])
            if not rows:
                continue
            # sample up to n_per_type per character
            picked = rows if len(rows) <= n_per_type else rng.sample(rows, n_per_type)
            for r in picked:
                samples.append({
                    "qtype": qtype,
                    "country": "en",
                    "character": ch,
                    "question": r["Question"],
                    # keep gold info if you want later
                    "gold_answer": r.get("Answer"),
                    "true_label": r.get("True Label"),
                })

    elif qtype == "cultural":
        # raw_questions: list[rows], not per character
        rows = raw_questions
        picked = rows if len(rows) <= n_per_type else rng.sample(rows, n_per_type)
        for r in picked:
            # We'll run cultural questions for each chosen character (so "character-conditioned generation")
            # If you want cultural without character conditioning, set character=None in main.
            for ch in characters:
                samples.append({
                    "qtype": qtype,
                    "country": "en",
                    "character": ch,
                    "question": r["Question"],
                    "gold_answer": r.get("Answer"),
                    "true_label": r.get("True Label"),
                    "country_list": r.get("country_list"),
                })

    elif qtype == "temporal":
        # raw_questions: list[rows]
        rows = raw_questions
        picked = rows if len(rows) <= n_per_type else rng.sample(rows, n_per_type)
        for r in picked:
            # temporal questions also run for each chosen character (character-conditioned)
            for ch in characters:
                samples.append({
                    "qtype": qtype,
                    "country": "en",
                    "character": ch,
                    "question": r["Question"],
                    "gold_answer": r.get("Answer"),
                    "true_label": r.get("True Label"),
                })

    return samples


# -----------------------
# Prompt + parsing
# -----------------------
def load_prompt_template(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_prompt_from_template(template, character, profile, question, k):
    prompt = template
    prompt = prompt.replace("{character}", character)
    prompt = prompt.replace("{profile}", profile)
    prompt = prompt.replace("{question}", question)
    prompt = prompt.replace("{k}", str(k))
    return prompt


def extract_json_object(text: str) -> Optional[dict]:
    """
    Try to extract first JSON object from text (robust to extra text).
    """
    # Fast path
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text)
        except Exception:
            pass

    # Find first {...} block (naive but practical)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        blob = text[start:end+1]
        try:
            return json.loads(blob)
        except Exception:
            return None
    return None


def normalize_candidates(obj: dict, k: int) -> Tuple[bool, List[dict]]:
    """
    Ensure output has candidates list with required fields.
    We don't hard-fail if length != k; we store whatever we got.
    """
    if not isinstance(obj, dict) or "candidates" not in obj:
        return False, []

    cands = obj["candidates"]
    if not isinstance(cands, list) or len(cands) == 0:
        return False, []

    out = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        ans = str(c.get("answer", "")).strip()
        rank = c.get("rank", None)
        cert = c.get("certainty", None)
        # basic sanitation
        try:
            rank = int(rank)
        except Exception:
            rank = None
        try:
            cert = float(cert)
        except Exception:
            cert = None
        out.append({"answer": ans, "rank": rank, "certainty": cert})

    ok = len(out) > 0
    return ok, out


# -----------------------
# Model runners
# -----------------------
def run_gpt_batch(
    client: Any,
    model: str,
    prompts: List[str],
    temperature: float,
    max_tokens: int = 512,
) -> List[str]:
    """
    Simple sequential calls (safe & easy). If you want speed later,
    you can parallelize, but start simple to validate outputs.
    """
    outputs = []
    for p in prompts:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": p},
        ]
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        outputs.append(resp.choices[0].message.content.strip())
    return outputs


def run_vllm_batch(
    llm: Any,
    prompts: List[str],
    temperature: float,
    seed: int,
    max_tokens: int = 512,
) -> List[str]:
    if SamplingParams is None:
        raise RuntimeError("vllm is not installed.")
    sp = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
        seed=seed,
        stop=[],
    )
    outs = llm.generate(prompts, sp)
    return [o.outputs[0].text.strip() for o in outs]


# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta_character_path", type=str, required=True)
    parser.add_argument("--cross_path", type=str, required=True)
    parser.add_argument("--cultural_path", type=str, required=True)
    parser.add_argument("--fact_path", type=str, required=True)
    parser.add_argument("--temporal_path", type=str, required=True)
    parser.add_argument("--prompt_template_path", type=str, required=True)

    parser.add_argument("--model_name", type=str, required=True, help="gpt-4o-mini or local vLLM model path/name")
    parser.add_argument("--use_gpt", action="store_true", help="Use OpenAI chat API")
    parser.add_argument("--openai_api_key", type=str, default=None)

    parser.add_argument("--k", type=int, default=5, choices=[3, 5])
    parser.add_argument("--n_per_type", type=int, default=10)
    parser.add_argument("--num_characters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=16, help="Used only for vLLM")
    parser.add_argument("--out_dir", type=str, default="outputs")
    args = parser.parse_args()

    set_seed(args.seed)

    # 1) Load EN characters
    en_chars = load_characters_en(args.meta_character_path)
    all_char_names = list(en_chars.keys())
    rng = random.Random(args.seed)
    picked_chars = all_char_names if len(all_char_names) <= args.num_characters else rng.sample(all_char_names, args.num_characters)

    # Use "profile" as given; you can switch to context Summary later.
    profiles = {ch: en_chars[ch]["profile"] for ch in picked_chars}

    # 2) Load question files (en only) & sample
    datasets = {
        "cross": load_questions_by_type("cross", args.cross_path),
        "cultural": load_questions_by_type("cultural", args.cultural_path),
        "fact": load_questions_by_type("fact", args.fact_path),
        "temporal": load_questions_by_type("temporal", args.temporal_path),
    }

    all_samples: List[Dict[str, Any]] = []
    for qtype, raw in datasets.items():
        sampled = sample_questions(
            qtype=qtype,
            raw_questions=raw,
            characters=picked_chars,
            n_per_type=args.n_per_type,
            seed=args.seed + hash(qtype) % 10000,  # stable-ish per type
        )
        all_samples.extend(sampled)

    # 3) Build prompts
# 3) Build prompts
    template = load_prompt_template(args.prompt_template_path)

    prompts: List[str] = []
    meta: List[Tuple[int, Dict[str, Any]]] = []

    for idx, s in enumerate(all_samples):
        ch = s["character"]
        prompt = build_prompt_from_template(
            template=template,
            character=ch,
            profile=profiles[ch],
            question=s["question"],
            k=args.k,
        )
        prompts.append(prompt)
        meta.append((idx, s))


    # 4) Run model
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    out_path = out_dir / f"gensel_candidates_{safe_model_slug(args.model_name)}_k{args.k}_n{args.n_per_type}_chars{args.num_characters}_seed{args.seed}.jsonl"

    # init model clients
    client = None
    llm = None

    if args.use_gpt:
        if OpenAI is None:
            raise RuntimeError("openai package not installed.")
        api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not provided.")
        client = OpenAI(api_key=api_key)
    else:
        if LLM is None:
            raise RuntimeError("vllm package not installed.")
        llm = LLM(model=args.model_name, dtype="bfloat16")


    # run + write streaming
    pbar = tqdm(total=len(prompts), desc="Generating", unit="q", dynamic_ncols=True)

    with open(out_path, "w", encoding="utf-8") as f:
        if args.use_gpt:
            for i, (idx, s) in enumerate(meta):
                raw = run_gpt_batch(client, args.model_name, [prompts[idx]], temperature=args.temperature)[0]
                obj = extract_json_object(raw)
                parse_ok, cands = (False, [])
                if obj is not None:
                    parse_ok, cands = normalize_candidates(obj, args.k)

                rec = {
                    "sample_id": f'{s["qtype"]}|{s["country"]}|{s["character"]}|{idx:04d}',
                    "qtype": s["qtype"],
                    "country": s["country"],
                    "character": s["character"],
                    "profile": profiles[s["character"]],
                    "question": s["question"],
                    "k": args.k,
                    "model": args.model_name,
                    "temperature": args.temperature,
                    "raw_text": raw,
                    "parse_ok": parse_ok,
                    "candidates": cands,
                    "gold_answer": s.get("gold_answer"),
                    "true_label": s.get("true_label"),
                    "country_list": s.get("country_list"),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                pbar.update(1)

        else:
            for start in range(0, len(prompts), args.batch_size):
                batch_prompts = prompts[start:start + args.batch_size]
                batch_raw = run_vllm_batch(llm, batch_prompts, temperature=args.temperature, seed=args.seed)

                for j, raw in enumerate(batch_raw):
                    global_idx = start + j
                    _, s = meta[global_idx]
                    obj = extract_json_object(raw)
                    parse_ok, cands = (False, [])
                    if obj is not None:
                        parse_ok, cands = normalize_candidates(obj, args.k)

                    rec = {
                        "sample_id": f'{s["qtype"]}|{s["country"]}|{s["character"]}|{global_idx:04d}',
                        "qtype": s["qtype"],
                        "country": s["country"],
                        "character": s["character"],
                        "profile": profiles[s["character"]],
                        "question": s["question"],
                        "k": args.k,
                        "model": args.model_name,
                        "temperature": args.temperature,
                        "raw_text": raw,
                        "parse_ok": parse_ok,
                        "candidates": cands,
                        "gold_answer": s.get("gold_answer"),
                        "true_label": s.get("true_label"),
                        "country_list": s.get("country_list"),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                f.flush()
                pbar.update(len(batch_prompts))



    pbar.close()
    print(f"✅ Saved: {out_path}")
    print(f"Characters used: {picked_chars}")
    print(f"Total samples: {len(all_samples)} (note: cultural/temporal are run per character)")


if __name__ == "__main__":
    main()
