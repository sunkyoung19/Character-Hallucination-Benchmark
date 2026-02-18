import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


# -------------------------
# Utils (reused)
# -------------------------
def safe_div(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full_like(num, np.nan)
    np.divide(num, den, out=out, where=den != 0)
    return out


def compute_accuracy_per_file(input_data):
    """input_data: list of dicts with keys ["True Label", "model_answer_number"]
    country - character 단위로 정보 저장 """
    y_true, y_pred = [], []
    for item in input_data:
        true_label = str(item.get("True Label")).strip()
        model_answer = str(item.get("model_answer_number")).strip()
        y_true.append(true_label)
        y_pred.append(model_answer)

    acc = accuracy_score(y_true, y_pred)
    correct = sum(yt == yp for yt, yp in zip(y_true, y_pred))
    total = len(y_true)
    return {
        "accuracy": round(acc * 100, 2),
        "correct": int(correct),
        "total": int(total),
    }


def make_block(df, group_cols, qtypes=("cross", "cultural", "fact", "temporal")):
    """df must contain *_correct and *_num columns for each question type."""
    c_cols = [f"{t}_correct" for t in qtypes]
    n_cols = [f"{t}_num" for t in qtypes]

    # 핵심: df에 컬럼이 반드시 있어야 함 (없으면 여기서 KeyError)
    g_correct = df.groupby(group_cols, dropna=False)[c_cols].sum()
    g_total = df.groupby(group_cols, dropna=False)[n_cols].sum()

    acc_mat = safe_div(g_correct.values, g_total.values) * 100
    acc = pd.DataFrame(
        acc_mat,
        index=g_correct.index,
        columns=[f"{t}_accuracy" for t in qtypes],
    ).round(2)

    row_acc = safe_div(g_correct.sum(axis=1).values, g_total.sum(axis=1).values) * 100
    acc["row_avg"] = np.round(row_acc, 2)

    col_acc_vals = safe_div(g_correct.sum().values, g_total.sum().values) * 100
    col_acc = pd.Series(col_acc_vals, index=[f"{t}_accuracy" for t in qtypes]).round(2)

    overall_acc = safe_div(g_correct.sum().sum(), g_total.sum().sum()) * 100
    col_acc["row_avg"] = round(float(overall_acc), 2)

    acc.loc["col_avg"] = col_acc

    nums = g_total.copy()
    nums["row_sum"] = nums.sum(axis=1)
    col_sum = nums.sum()
    col_sum.name = "col_sum"
    nums = pd.concat([nums, col_sum.to_frame().T])

    return acc, nums


# -------------------------
# New: result.md builder from explicit 4 json paths
# -------------------------
def load_json(path: Path):
    '''
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    에러 디버깅 위한 코드
    '''
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError as e:
        raise UnicodeDecodeError(
            e.encoding, e.object, e.start, e.end,
            f"{e.reason} (file={path})"
        )


def build_character_meta(meta_character_path: Path):
    character_info = pd.read_json(meta_character_path)

    melted = (
        character_info.reset_index()
        .melt(
            id_vars="index",
            value_vars=["china", "en", "korea", "spain", "indonesia"],  # ✅ mexico 제거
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
    return expanded



def json_to_long_rows(qtype: str, data: dict):
    """
    각 qtype json은 (대략) data[country][character] = list[rows] 형태.
    -> long rows: country, character_name, Question Type, accuracy, correct, total
    """
    rows_out = []
    for country, chars in data.items():
        if not isinstance(chars, dict):
            continue
        for character_name, mc_list in chars.items():
            if not isinstance(mc_list, list):
                continue
            stats = compute_accuracy_per_file(mc_list)
            rows_out.append(
                {
                    "Question Type": qtype,
                    "Country": country,
                    "character_name": character_name,
                    "accuracy": stats["accuracy"],
                    "correct": stats["correct"],
                    "total": stats["total"],
                }
            )
    return rows_out


def make_result_md_from_jsons(
    output_dir: Path,
    cross_json: Path,
    cultural_json: Path,
    fact_json: Path,
    temporal_json: Path,
    meta_character_path: Path,
    output_md_name: str = "result.md",
):
    qtype_paths = {
        "cross": cross_json,
        "cultural": cultural_json,
        "fact": fact_json,
        "temporal": temporal_json,
    }

    # 1) Load 4 json (**exclude mexico)
    EXCLUDE_COUNTRIES = {"mexico"}
    data_dict = {}
    for q, p in qtype_paths.items():
        if p is None:
            continue
        if not p.exists():
            raise FileNotFoundError(f"Missing file: {p}")
        raw = load_json(p)

        # ✅ mexico 제거
        if isinstance(raw, dict):
            raw = {k: v for k, v in raw.items() if k not in EXCLUDE_COUNTRIES}

        data_dict[q] = raw

    # 2) meta load
    meta_df = build_character_meta(meta_character_path)
    # 필요한 컬럼 (history/time은 meta에 있어야 함)
    info_cols = ["character", "country", "history", "time"]

    # 3) qtype별 long rows 만들기
    long_rows = []
    for qtype, data in data_dict.items():
        long_rows.extend(json_to_long_rows(qtype, data))

    long_df = pd.DataFrame(long_rows)

    if long_df.empty:
        raise RuntimeError("No rows produced from json files. Check json structure.")

    # 4) (character × qtype)로 집계 -> wide 형태로 만들기
    #    여기서 중요한 점:
    #    어떤 (character, qtype)이 아예 없을 수 있으니,
    #    최종 wide에서 4개 qtype 컬럼이 항상 생기도록 reindex로 강제 생성.
    agg = (
        long_df.groupby(["character_name", "Question Type"])
        .agg(
            # accuracy는 per-file 단일값이라 mean=동일하지만, 일단 유지
            accuracy=("accuracy", "mean"),
            correct=("correct", "sum"),
            total=("total", "sum"),
        )
        .unstack("Question Type")
    )

    # 4-1) 누락 qtype 강제 생성
    qtypes = ["cross", "cultural", "fact", "temporal"]
    for metric in ["accuracy", "correct", "total"]:
        if (metric,) not in agg.columns.names:
            pass
    # unstack 결과 columns는 MultiIndex: (metric, qtype)
    # 없는 qtype 컬럼을 만들어주기
    full_cols = pd.MultiIndex.from_product(
        [["accuracy", "correct", "total"], qtypes],
        names=agg.columns.names,
    )
    agg = agg.reindex(columns=full_cols)

    # 5) 컬럼명 flatten: cross_correct, cross_num 등
    new_cols = []
    for metric, qtype in agg.columns:
        if metric == "accuracy":
            new_cols.append(f"{qtype}_accuracy")
        elif metric == "correct":
            new_cols.append(f"{qtype}_correct")
        else:
            new_cols.append(f"{qtype}_num")
    wide_df = agg.copy()
    wide_df.columns = new_cols
    wide_df = wide_df.reset_index()

    # 6) meta merge (character_name -> meta.character)
    merged_df = (
        wide_df.merge(
            meta_df[info_cols],
            left_on="character_name",
            right_on="character",
            how="left",
        )
        .drop(columns=["character"])
    )
    merged_df = merged_df[~merged_df["country"].isin(EXCLUDE_COUNTRIES)].copy()

    # 7) present 처리: present 캐릭터는 cross/temporal은 "적용 대상이 아니다" 규칙 유지
    mask_present = merged_df["time"] == "present"

    ct_cols_acc = [c for c in merged_df.columns if (c.startswith("cross_") or c.startswith("temporal_")) and c.endswith("_accuracy")]
    ct_cols_num = [c for c in merged_df.columns if (c.startswith("cross_") or c.startswith("temporal_")) and c.endswith("_num")]
    ct_cols_cor = [c for c in merged_df.columns if (c.startswith("cross_") or c.startswith("temporal_")) and c.endswith("_correct")]

    merged_df.loc[mask_present, ct_cols_acc] = np.nan
    merged_df.loc[mask_present, ct_cols_num] = 0
    merged_df.loc[mask_present, ct_cols_cor] = 0

    # 8) NaN 보정: num/correct는 0, accuracy는 그대로 NaN 허용
    num_cols = [c for c in merged_df.columns if c.endswith("_num")]
    cor_cols = [c for c in merged_df.columns if c.endswith("_correct")]
    merged_df[num_cols] = merged_df[num_cols].fillna(0).astype(int)
    merged_df[cor_cols] = merged_df[cor_cols].fillna(0).astype(int)

    # 9) groupings 별 표 생성
    groupings = {
        "Country": ["country"],
        "History": ["history"],
        "Time": ["time"],
        "History & Time": ["history", "time"],
    }

    markdown_lines = []
    for name, cols in groupings.items():
        acc_tbl, num_tbl = make_block(merged_df, cols, qtypes=tuple(qtypes))
        markdown_lines.append(f"### Accuracy by {name}\n")
        markdown_lines.append(acc_tbl.to_markdown())
        markdown_lines.append("\n")
        markdown_lines.append(f"### Num by {name}\n")
        markdown_lines.append(num_tbl.to_markdown())
        markdown_lines.append("\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / output_md_name
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(markdown_lines))

    print(f"✅ result.md generated: {out_path}")


if __name__ == "__main__":
    # ====== 너의 실제 경로로 맞춰 둔 예시 ======
    base = Path("/Users/hansunkyoung/Desktop/HLI lab/Research_Character Hallucination (2025.11~)/Character-Hallucination-Benchmark/data/prediction_data/gpt-4o-mini_test_data_check_fin_0-shot/['birth', 'Nationality', 'Summary']")

    cross_json = base / "cross_evaluation_result.json"
    cultural_json = base / "cultural_evaluation_result.json"
    fact_json = base / "fact_evaluation_result.json"
    temporal_json = base / "temporal_evaluation_result.json"

    # meta_character.json 경로는 네 repo 구조에 맞춰 수정 가능
    meta_character_path = Path("/Users/hansunkyoung/Desktop/HLI lab/Research_Character Hallucination (2025.11~)/Character-Hallucination-Benchmark/CHARM/source_data/meta_character.json")

    make_result_md_from_jsons(
        output_dir=base,
        cross_json=cross_json,
        cultural_json=cultural_json,
        fact_json=fact_json,
        temporal_json=temporal_json,
        meta_character_path=meta_character_path,
        output_md_name="result.md",
    )
