import json
import argparse
from pathlib import Path

import pandas as pd

def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] JSON decode fail at line {line_no}")
                continue

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="analysis_out")
    ap.add_argument("--raw_preview_chars", type=int, default=200)
    args = ap.parse_args()

    in_path = Path(args.jsonl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(read_jsonl(in_path))

    # --------
    # (A) samples table
    # --------
    samples = []
    cand_rows = []

    for r in rows:
        # samples row
        samples.append({
            "sample_id": r.get("sample_id"),
            "qtype": r.get("qtype"),
            "country": r.get("country"),
            "character": r.get("character"),
            "k": r.get("k"),
            "model": r.get("model"),
            "temperature": r.get("temperature"),
            "parse_ok": r.get("parse_ok", False),
            "question": r.get("question"),
            "gold_answer": r.get("gold_answer"),
            "true_label": r.get("true_label"),
            "country_list": r.get("country_list"),
            # raw_text는 너무 길 수 있어서 preview만
            "raw_preview": (r.get("raw_text","")[:args.raw_preview_chars] if r.get("raw_text") else ""),
            "raw_len": (len(r.get("raw_text","")) if r.get("raw_text") else 0),
        })

        # candidates rows
        cands = r.get("candidates") or []
        for i, c in enumerate(cands):
            cand_rows.append({
                "sample_id": r.get("sample_id"),
                "qtype": r.get("qtype"),
                "character": r.get("character"),
                "cand_i": i,
                "answer": (c.get("answer") if isinstance(c, dict) else None),
                "rank": (c.get("rank") if isinstance(c, dict) else None),
                "certainty": (c.get("certainty") if isinstance(c, dict) else None),
            })

    df_samples = pd.DataFrame(samples)
    df_cands = pd.DataFrame(cand_rows)

    # --------
    # Quick summary tables
    # --------
    summary_parse = (
        df_samples.groupby(["qtype", "character"], dropna=False)["parse_ok"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"mean": "parse_ok_rate"})
        .sort_values(["qtype", "parse_ok_rate"], ascending=[True, True])
    )

    # rank=1 후보만 따로
    df_top1 = df_cands[df_cands["rank"] == 1].copy()
    top1_cert = (
        df_top1.groupby(["qtype", "character"], dropna=False)["certainty"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .rename(columns={"mean": "top1_cert_mean", "std": "top1_cert_std"})
    )

    # save
    df_samples.to_csv(out_dir / "samples.csv", index=False)
    df_cands.to_csv(out_dir / "candidates.csv", index=False)
    summary_parse.to_csv(out_dir / "summary_parse_ok.csv", index=False)
    top1_cert.to_csv(out_dir / "summary_top1_certainty.csv", index=False)

    # parquet도 같이 (대용량이면 훨씬 빠름)
    df_samples.to_parquet(out_dir / "samples.parquet", index=False)
    df_cands.to_parquet(out_dir / "candidates.parquet", index=False)

    print("✅ Saved:")
    print(f" - {out_dir/'samples.csv'}")
    print(f" - {out_dir/'candidates.csv'}")
    print(f" - {out_dir/'summary_parse_ok.csv'}")
    print(f" - {out_dir/'summary_top1_certainty.csv'}")

if __name__ == "__main__":
    main()
