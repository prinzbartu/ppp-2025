
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Phishing-Email-Dataset"

csv_files = sorted(DATA_DIR.glob("*.csv"))  
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in: {DATA_DIR}")

ENCODINGS = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]

dfs = []
log_rows = []

for fp in csv_files:
    df = None
    used_enc = None
    err = None

    for enc in ENCODINGS:
        try:
            df = pd.read_csv(
                fp,
                encoding=enc,
                engine="python",
                on_bad_lines="skip"
            )
            used_enc = enc
            break
        except Exception as e:
            err = e
            continue

    if df is None:
        try:
            df = pd.read_csv(
                fp,
                encoding="latin-1",
                engine="python",
                on_bad_lines="skip"
            )
            used_enc = "latin-1(fallback)"
        except Exception as e:
            err = e

    if df is None:
        print(f"[ERROR] Could not read {fp.name}: {err}")
        log_rows.append({"file": fp.name, "status": "failed", "encoding": None, "error": str(err)})
        continue

    df["__source_file"] = fp.name
    dfs.append(df)
    log_rows.append({"file": fp.name, "status": "ok", "encoding": used_enc, "rows": len(df)})

if not dfs:
    raise RuntimeError("No CSVs could be loaded. See errors above.")

combined_df = pd.concat(dfs, ignore_index=True)

out_combined = BASE_DIR / "combined_phishing_emails.csv"
out_log = BASE_DIR / "csv_load_log.csv"

combined_df.to_csv(out_combined, index=False)
pd.DataFrame(log_rows).to_csv(out_log, index=False)

print(f"Combined {len(dfs)} CSV files")
print(f"Rows: {combined_df.shape[0]} | Cols: {combined_df.shape[1]}")
print(f"Saved combined to: {out_combined}")
print(f"Saved loader log to: {out_log}")
