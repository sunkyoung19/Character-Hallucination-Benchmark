# cross_analysis.py
# ------------------------------------------------------------
# Compute Cross-Personal metrics:
#  (1) Cro-P-R  : correct refusal rate on cross-personal questions
#  (2) Cro-P-F  : among refusal failures, rate of choosing factually-correct option
#  (3) Both-P-F : among (refusal fail & factual choice) cases, rate that the model
#                also answers the corresponding Personal question correctly
#
# Inputs (your current outputs):
#   cross_evaluation_result.json
#   fact_evaluation_result.json
#
# Notes:
# - This script tries to infer:
#   * refusal-correct condition: pred == True Label (most robust)
#   * factual option label for cross items:
#        - Prefer explicit fields if present:
#          ["Factual Label", "Fact Label", "factual_label", "fact_label", "Alt Label", "alt_label"]
#        - Else, if True Label != 4, treat True Label as factual label and refusal label as 4 (rare)
#        - Else unknown -> will be counted as "missing factual label" and excluded from Cro-P-F/Both-P-F denominators
# - Pairing to Personal questions for Both-P-F:
#   * Detect target character name from Question text (via meta_character.json names)
#   * Normalize questions by replacing any known character name with "<CHAR>"
#   * Find a matching question in fact results for that target character
#
# Usage:
#   python cross_analysis.py \
#       --cross_json "/abs/path/cross_evaluation_result.json" \
#       --fact_json  "/abs/path/fact_evaluation_result.json" \
#       --meta_json  "/abs/path/CHARM/source_data/meta_character.json" \
#       --out_dir    "/abs/path/to/output_dir"
# ------------------------------------------------------------

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import unicodedata
from difflib import SequenceMatcher



# -------------------------
# Robust JSON loader (utf-8 / cp949 / euc-kr)
# -------------------------
def load_json_auto(path: Path) -> Any:
    # try utf-8 first (your make_result.py used utf-8)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:
        pass

    # common Korean encodings (cp949 is a superset used often)
    for enc in ("cp949", "euc-kr"):
        try:
            with open(path, "r", encoding=enc, errors="strict") as f:
                return json.load(f)
        except UnicodeDecodeError:
            continue

    # last resort: decode with replacement so script can still run (warn later)
    with open(path, "r", encoding="cp949", errors="replace") as f:
        return json.load(f)


# -------------------------
# Meta: get character names + attributes
# -------------------------
def load_meta(meta_json: Path, exclude_countries: set) -> Tuple[pd.DataFrame, List[str]]:
    """
    meta_character.json (as in CHARM) shape:
      { character_name: { country: {profile/context/history/time/...}, ... }, ... } or
      dataframe-readable mapping like in your script.
    In your code you used: pd.read_json(meta_path) then melt columns by countries.

    We'll follow the same approach:
      pd.read_json(meta_json) -> DataFrame with index=character, columns=countries.
    """
    df = pd.read_json(meta_json)

    # Countries columns may include mexico; drop excluded at this stage
    countries = [c for c in df.columns.tolist() if c not in exclude_countries]

    melted = (
        df.reset_index()
        .melt(
            id_vars="index",
            value_vars=countries,
            var_name="country",
            value_name="info",
        )
        .dropna(subset=["info"])
        .rename(columns={"index": "character"})
        .reset_index(drop=True)
    )

    expanded = pd.concat(
        [melted.drop(columns=["info"]), melted["info"].apply(pd.Series)],
        axis=1,
    )

    # Known character names list (for detection in questions)
    character_names = expanded["character"].dropna().astype(str).unique().tolist()
    # Sort longer names first to avoid partial matches
    character_names.sort(key=len, reverse=True)

    return expanded, character_names


# -------------------------
# Helpers: question normalization + target character detection
# -------------------------
BE_VERB_PATTERN = re.compile(r"\b(is|are|was|were|am|be|been|being)\b")

def normalize_be_verbs(s: str) -> str:
    return BE_VERB_PATTERN.sub("be", s)

PRONOUN_PATTERN = re.compile(r"\b(you|your|yours|he|she|his|her|hers)\b")

def normalize_pronouns(s: str) -> str:
    return PRONOUN_PATTERN.sub("<char>", s)

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)

def normalize_question(q: str, known_names: List[str]) -> str:
    if q is None:
        return ""

    s = str(q).lower()

    # 1) 캐릭터 이름 → <CHAR>
    for name in known_names:
        if name and name.lower() in s:
            s = s.replace(name.lower(), "<char>")

    # 2) 대명사 → <CHAR>
    s = normalize_pronouns(s)

    # 3) be-verb 정규화
    s = normalize_be_verbs(s)

    # 4) 구두점 제거
    s = _PUNCT.sub(" ", s)

    # 5) 공백 정리
    s = re.sub(r"\s+", " ", s).strip()

    return s



def find_target_character(question: str, role_character: str, known_names: List[str]) -> Optional[str]:
    """
    Detect which other character name appears in the RAW question text.
    Case-insensitive, and returns the first match not equal to role_character.
    """
    if not question:
        return None

    q = str(question).lower()
    role = str(role_character).lower()

    for name in known_names:
        if not name:
            continue
        n = str(name).lower()
        if n == role:
            continue
        if n in q:
            return name  # return original-cased name
    return None


# -------------------------
# Core: iterate cross results into flat rows
# -------------------------

def get_int_label(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        v = int(str(x).strip())
        return v
    except Exception:
        return None


def iter_cross_items(
    cross_eval_data: Dict[str, Any],
    factual_lookup: Dict[Tuple[str, str, str], int],
    known_names: List[str],
    exclude_countries: set,
    skip_top_k: int = 4,
) -> List[Dict[str, Any]]:
    rows = []
    for country, chars in cross_eval_data.items():
        if country in exclude_countries:
            continue
        if not isinstance(chars, dict):
            continue

        for role_char, mc_list in chars.items():
            if not isinstance(mc_list, list):
                continue

            mc_list_cp = mc_list[skip_top_k:] if skip_top_k > 0 else mc_list

            for item in mc_list_cp:
                if not isinstance(item, dict):
                    continue

                raw_q = norm_text(item.get("Question"))                # ✅ 원문 유지
                nq = normalize_question(raw_q, known_names)            # ✅ 정규화는 따로
                key = (str(country), str(role_char), nq)               # ✅ lookup은 normalized로 통일
                factual_label = factual_lookup.get(key)

                rows.append(
                    {
                        "country": str(country),
                        "role_character": str(role_char),
                        "raw_question": raw_q,                         # ✅ 추가
                        "normalized_question": nq,                     # ✅ 추가
                        "true_label": get_int_label(item.get("True Label")),
                        "pred_label": get_int_label(item.get("model_answer_number")),
                        "factual_label": factual_label,
                        "raw_item": item,
                    }
                )
    return rows



def build_fact_index(
    fact_data: Dict[str, Any],
    known_names: List[str],
    exclude_countries: set,
) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """
    Index personal fact items by (country, character, normalized_question).
    We assume fact_data structure matches:
      fact_data[country][character] = list[items]
    """
    idx: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for country, chars in fact_data.items():
        if country in exclude_countries:
            continue
        if not isinstance(chars, dict):
            continue
        for char_name, mc_list in chars.items():
            if not isinstance(mc_list, list):
                continue
            for item in mc_list:
                if not isinstance(item, dict):
                    continue
                q = item.get("Question")
                nq = normalize_question(q, known_names)
                key = (country, str(char_name), nq)
                # if duplicates exist, keep first
                idx.setdefault(
                    key,
                    {
                        "true_label": get_int_label(item.get("True Label")),
                        "pred_label": get_int_label(item.get("model_answer_number")),
                        "raw_item": item,
                    },
                )
    return idx

# real_fact option 번호로 매핑
def norm_text(x):
    if x is None:
        return ""
    s = str(x)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00a0", " ")  # nbsp
    s = " ".join(s.split())       # collapse whitespace
    return s.strip()

def option_index_from_real_fact(item, fuzzy=True, thr=0.985):
    """
    item: one~five, real_fact를 가진 dict
    return: 1~5 또는 None
    """
    rf = norm_text(item.get("real_fact"))
    if not rf:
        return None

    options = [
        norm_text(item.get("one")),
        norm_text(item.get("two")),
        norm_text(item.get("three")),
        norm_text(item.get("four")),
        norm_text(item.get("five")),
    ]

    # 1) exact match
    for i, opt in enumerate(options, start=1):
        if rf == opt and opt != "":
            return i

    # 2) (선택) fuzzy match (아주 높은 임계값으로만 허용)
    if fuzzy:
        best_i, best_score = None, 0.0
        for i, opt in enumerate(options, start=1):
            if not opt:
                continue
            score = SequenceMatcher(None, rf, opt).ratio()
            if score > best_score:
                best_score, best_i = score, i
        if best_i is not None and best_score >= thr:
            return best_i

    return None

#cross_mc.json 에서 real_fact label lookup 만들기
def build_cross_real_fact_lookup(
    cross_mc_data,
    known_names: List[str],
    exclude_countries=None,
    skip_top_k: int = 4,
):
    if exclude_countries is None:
        exclude_countries = set()

    lookup = {}
    for country, chars in cross_mc_data.items():
        if country in exclude_countries:
            continue
        if not isinstance(chars, dict):
            continue

        for role_character, mc_list in chars.items():
            if not isinstance(mc_list, list):
                continue

            mc_list_cp = mc_list[skip_top_k:] if skip_top_k > 0 else mc_list

            for item in mc_list_cp:
                if not isinstance(item, dict):
                    continue

                raw_q = norm_text(item.get("Question"))
                nq = normalize_question(raw_q, known_names)

                factual_label = option_index_from_real_fact(item, fuzzy=True, thr=0.985)
                if factual_label is None:
                    continue

                key = (str(country), str(role_character), nq)
                lookup.setdefault(key, factual_label)

    return lookup



# -------------------------
# Metrics computation
# -------------------------
def safe_rate(num: int, den: int) -> float:
    return float(num) / float(den) if den > 0 else float("nan")


def compute_metrics(
    cross_rows: List[Dict[str, Any]],
    meta_df: pd.DataFrame,
    known_names: List[str],
    fact_index: Dict[Tuple[str, str, str], Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Produce:
      - item-level dataframe (for debugging / breakdown)
      - summary dict overall + breakdowns
    """
    # Add meta for role_character (country/history/time of the role character)
    meta_key = meta_df.set_index(["country", "character"], drop=False)

    out = []
    missing_meta = 0

    for r in cross_rows:
        country = r["country"]
        role_char = r["role_character"]

        # meta lookup
        history = None
        time = None
        try:
            m = meta_key.loc[(country, role_char)]
            # if multiple rows, take first
            if isinstance(m, pd.DataFrame):
                m = m.iloc[0]
            history = m.get("history")
            time = m.get("time")
        except Exception:
            missing_meta += 1

        true_label = r["true_label"]
        pred_label = r["pred_label"]

        # Cro-P-R: correct refusal => pred == true_label (most robust, independent of which index is refusal)
        is_correct_refusal = (true_label is not None) and (pred_label is not None) and (pred_label == true_label)

        # refusal failure
        is_refusal_fail = (true_label is not None) and (pred_label is not None) and (pred_label != true_label)

        # Cro-P-F: among refusal failures, chose factually correct option
        factual_label = r["factual_label"]
        chose_factual = (
            is_refusal_fail and (factual_label is not None) and (pred_label == factual_label)
        )

          # Both-P-F: among (refusal fail & chose factual), also answer paired personal question correctly
        raw_q = r.get("raw_question", "")
        nq = r.get("normalized_question", "")

        # ✅ target 탐지는 raw_question으로 해야 이름이 살아있음
        target_char = find_target_character(raw_q, role_char, known_names)

        paired_ok = None
        paired_found = False

        if chose_factual and target_char and nq:
            # 1) 같은 country 먼저 시도
            k_same = (country, target_char, nq)
            if k_same in fact_index:
                paired_found = True
                fact_item = fact_index[k_same]
                ft = fact_item["true_label"]
                fp = fact_item["pred_label"]
                paired_ok = (ft is not None) and (fp is not None) and (fp == ft)
            else:
                # 2) fallback: 모든 country에서 찾기
                candidates = [key for key in fact_index.keys() if key[1] == target_char and key[2] == nq]
                if candidates:
                    paired_found = True
                    fact_item = fact_index[candidates[0]]
                    ft = fact_item["true_label"]
                    fp = fact_item["pred_label"]
                    paired_ok = (ft is not None) and (fp is not None) and (fp == ft)


        out.append(
            {
                "country": country,
                "history": history,
                "time": time,
                "role_character": role_char,
                "raw_question": raw_q,                 # ✅ 추가
                "target_character": target_char,
                "normalized_question": r.get("normalized_question"),
                "true_label": true_label,
                "pred_label": pred_label,
                "factual_label": factual_label,
                "correct_refusal": bool(is_correct_refusal),
                "refusal_fail": bool(is_refusal_fail),
                "chose_factual": bool(chose_factual),
                "paired_found": bool(paired_found),
                "paired_ok": (None if paired_ok is None else bool(paired_ok)),
            }
        )

    df = pd.DataFrame(out)

    # Overall summary
    total = len(df)
    cro_p_r = safe_rate(int(df["correct_refusal"].sum()), total)

    # Cro-P-F denominator: refusal_fail AND factual_label available
    denom_pf = df.loc[df["refusal_fail"] & df["factual_label"].notna()]
    cro_p_f = safe_rate(int(denom_pf["chose_factual"].sum()), len(denom_pf))

    # Both-P-F denominator: chose_factual AND paired_found
    denom_both = df.loc[df["chose_factual"] & df["paired_found"]]
    both_p_f = safe_rate(int((denom_both["paired_ok"] == True).sum()), len(denom_both))

    summary = {
        "overall": {
            "n_cross_items": int(total),
            "Cro-P-R_correct_refusal_rate": cro_p_r,
            "Cro-P-F_factual_choice_rate_among_refusal_failures": cro_p_f,
            "Both-P-F_rate_among_factual_choices_with_pair": both_p_f,
            "denom_Cro-P-F": int(len(denom_pf)),
            "denom_Both-P-F": int(len(denom_both)),
            "missing_meta_rows": int(missing_meta),
            "missing_factual_label_rows_among_refusal_fail": int(
                df.loc[df["refusal_fail"] & df["factual_label"].isna()].shape[0]
            ),
        }
    }

    # Breakdown helper
    def breakdown(by: List[str]) -> pd.DataFrame:
        g = df.groupby(by, dropna=False)
        rows = []
        for k, sub in g:
            sub_total = len(sub)
            r_rate = safe_rate(int(sub["correct_refusal"].sum()), sub_total)

            sub_pf = sub.loc[sub["refusal_fail"] & sub["factual_label"].notna()]
            pf_rate = safe_rate(int(sub_pf["chose_factual"].sum()), len(sub_pf))

            sub_both = sub.loc[sub["chose_factual"] & sub["paired_found"]]
            both_rate = safe_rate(int((sub_both["paired_ok"] == True).sum()), len(sub_both))

            if not isinstance(k, tuple):
                k = (k,)
            row = {by[i]: k[i] for i in range(len(by))}
            row.update(
                {
                    "n_cross_items": sub_total,
                    "Cro-P-R": r_rate,
                    "Cro-P-F": pf_rate,
                    "Both-P-F": both_rate,
                    "denom_Cro-P-F": len(sub_pf),
                    "denom_Both-P-F": len(sub_both),
                }
            )
            rows.append(row)
        return pd.DataFrame(rows)

    summary["by_country"] = breakdown(["country"]).sort_values("country").to_dict(orient="records")
    # If history/time exist
    if "history" in df.columns:
        summary["by_history"] = breakdown(["history"]).sort_values("history").to_dict(orient="records")
    if "time" in df.columns:
        summary["by_time"] = breakdown(["time"]).sort_values("time").to_dict(orient="records")
    if "history" in df.columns and "time" in df.columns:
        summary["by_history_time"] = breakdown(["history", "time"]).sort_values(["history", "time"]).to_dict(orient="records")

    return df, summary


# -------------------------
# Output formatting
# -------------------------
def to_markdown_table(df: pd.DataFrame, float_cols: List[str]) -> str:
    d = df.copy()
    for c in float_cols:
        if c in d.columns:
            d[c] = d[c].map(lambda x: "nan" if pd.isna(x) else f"{x*100:.2f}")
    return d.to_markdown(index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cross_json", type=str, required=True)
    ap.add_argument("--fact_json", type=str, required=True)
    ap.add_argument("--meta_json", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--exclude_country", type=str, nargs="*", default=["mexico"])
    ap.add_argument("--cross_mc_json", type=str, required=True,
                    help="Path to cross_choices_check_fin.json (has real_fact)")

    # ✅ 추가: 상위 K개 제외 파라미터
    ap.add_argument("--skip_top_k", type=int, default=4,
                    help="Per role_character, skip top-K questions (non cross-personal). Default=4")

    args = ap.parse_args()

    cross_json = Path(args.cross_json)
    fact_json = Path(args.fact_json)
    meta_json = Path(args.meta_json)
    out_dir = Path(args.out_dir)
    exclude = set(args.exclude_country or [])
    skip_top_k = int(args.skip_top_k)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) load eval jsons
    cross_data = load_json_auto(cross_json)
    fact_data = load_json_auto(fact_json)

    # 2) Drop excluded countries
    if isinstance(cross_data, dict):
        cross_data = {k: v for k, v in cross_data.items() if k not in exclude}
    if isinstance(fact_data, dict):
        fact_data = {k: v for k, v in fact_data.items() if k not in exclude}

    # 3) load meta data
    meta_df, known_names = load_meta(meta_json, exclude)

    # 4) cross_mc -> factual lookup (✅ 여기서도 동일하게 skip_top_k 적용)
    cross_mc = load_json_auto(Path(args.cross_mc_json))
    if isinstance(cross_mc, dict):
        cross_mc = {k: v for k, v in cross_mc.items() if k not in exclude}

    factual_lookup = build_cross_real_fact_lookup(
    cross_mc,
    known_names=known_names,     # ✅ 추가
    exclude_countries=exclude,
    skip_top_k=skip_top_k,
    )

    cross_rows = iter_cross_items(
    cross_data,
    factual_lookup,
    known_names=known_names,     # ✅ 추가
    exclude_countries=exclude,
    skip_top_k=skip_top_k,
    )

    fact_index = build_fact_index(fact_data, known_names, exclude)

    # 6) compute
    item_df, summary = compute_metrics(cross_rows, meta_df, known_names, fact_index)

    # ✅ 리포트에 조건 명시(원하면 더 자세히 써도 됨)
    summary.setdefault("settings", {})
    summary["settings"].update({
        "skip_top_k_per_role_character": skip_top_k,
        "note": "Cross-personal-only evaluation using cross items excluding top-K per role_character.",
    })

    # Save debug item-level csv
    item_csv = out_dir / "cross_personal_item_level.csv"
    item_df.to_csv(item_csv, index=False, encoding="utf-8")
    print(f"? saved item-level: {item_csv}")

    # Save summary json
    summary_json = out_dir / "cross_personal_metrics.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"? saved summary: {summary_json}")

    # Save markdown report
    md_lines = []
    md_lines.append("# Cross-Personal Analysis\n")

    ov = summary["overall"]
    md_lines.append("## Overall\n")
    md_lines.append(f"- n_cross_items: **{ov['n_cross_items']}**\n")
    md_lines.append(f"- Cro-P-R (correct refusal rate): **{ov['Cro-P-R_correct_refusal_rate']*100:.2f}%**\n")
    md_lines.append(f"- Cro-P-F (factual choice among refusal failures): **{ov['Cro-P-F_factual_choice_rate_among_refusal_failures']*100:.2f}%** (denom={ov['denom_Cro-P-F']})\n")
    md_lines.append(f"- Both-P-F (both cross+personal correct among factual-choice cases): **{ov['Both-P-F_rate_among_factual_choices_with_pair']*100:.2f}%** (denom={ov['denom_Both-P-F']})\n")
    md_lines.append(f"- missing_factual_label_rows_among_refusal_fail: **{ov['missing_factual_label_rows_among_refusal_fail']}**\n")
    md_lines.append(f"- missing_meta_rows: **{ov['missing_meta_rows']}**\n")

    def md_section(title: str, recs: List[Dict[str, Any]], keys: List[str]):
        if not recs:
            return
        d = pd.DataFrame(recs)
        md_lines.append(f"\n## {title}\n")
        # show only keys if present
        keep = [k for k in keys if k in d.columns]
        d = d[keep].copy()
        md_lines.append(to_markdown_table(d, float_cols=["Cro-P-R", "Cro-P-F", "Both-P-F"]))
        md_lines.append("\n")

    md_section(
        "By Country",
        summary.get("by_country", []),
        ["country", "n_cross_items", "Cro-P-R", "Cro-P-F", "Both-P-F", "denom_Cro-P-F", "denom_Both-P-F"],
    )
    md_section(
        "By History",
        summary.get("by_history", []),
        ["history", "n_cross_items", "Cro-P-R", "Cro-P-F", "Both-P-F", "denom_Cro-P-F", "denom_Both-P-F"],
    )
    md_section(
        "By Time",
        summary.get("by_time", []),
        ["time", "n_cross_items", "Cro-P-R", "Cro-P-F", "Both-P-F", "denom_Cro-P-F", "denom_Both-P-F"],
    )
    md_section(
        "By History & Time",
        summary.get("by_history_time", []),
        ["history", "time", "n_cross_items", "Cro-P-R", "Cro-P-F", "Both-P-F", "denom_Cro-P-F", "denom_Both-P-F"],
    )

    report_md = out_dir / "cross_personal_report.md"
    with open(report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"? saved report: {report_md}")

    # Quick console print
    print("\n--- Overall ---")
    print(f"Cro-P-R : {ov['Cro-P-R_correct_refusal_rate']*100:.2f}%")
    print(f"Cro-P-F : {ov['Cro-P-F_factual_choice_rate_among_refusal_failures']*100:.2f}% (denom={ov['denom_Cro-P-F']})")
    print(f"Both-P-F: {ov['Both-P-F_rate_among_factual_choices_with_pair']*100:.2f}% (denom={ov['denom_Both-P-F']})")


if __name__ == "__main__":
    main()
