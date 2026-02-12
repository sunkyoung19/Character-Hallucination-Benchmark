import argparse, json
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    jsonl = Path(args.jsonl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    bad = 0
    with jsonl.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                bad += 1

    print(f"Loaded rows: {len(rows)}, bad lines: {bad}")
    if not rows:
        print("No rows parsed. Check jsonl format.")
        return

    df = pd.json_normalize(rows, sep=".")
    out_csv = out_dir / (jsonl.stem + ".flat.csv")
    out_parquet = out_dir / (jsonl.stem + ".flat.parquet")

    df.to_csv(out_csv, index=False)
    df.to_parquet(out_parquet, index=False)
    print("Saved:", out_csv)
    print("Saved:", out_parquet)
    print("Columns:", len(df.columns))

if __name__ == "__main__":
    main()