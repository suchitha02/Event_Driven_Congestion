"""
prepare_data.py
Copies the raw uploaded CSV into the project data/ directory
and runs a quick validation check.

Run from project root:
    python prepare_data.py --src <path_to_csv>
"""

import os, sys, shutil, argparse
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

REQUIRED_COLS = [
    "event_type", "event_cause", "priority", "status",
    "start_datetime", "latitude", "longitude", "zone", "corridor",
]


def validate(df: pd.DataFrame) -> list:
    issues = []
    for col in REQUIRED_COLS:
        if col not in df.columns:
            issues.append(f"Missing required column: {col}")
    if "start_datetime" in df.columns:
        parsed = pd.to_datetime(df["start_datetime"], format="mixed", utc=True, errors="coerce")
        null_pct = parsed.isna().mean() * 100
        if null_pct > 10:
            issues.append(f"start_datetime has {null_pct:.1f}% unparseable values")
    return issues


def prepare(src: str):
    dst = os.path.join(DATA_DIR, "events.csv")
    shutil.copy2(src, dst)
    print(f"✓ Copied {src} → {dst}")

    df = pd.read_csv(dst)
    print(f"✓ Loaded {len(df):,} rows × {len(df.columns)} columns")

    issues = validate(df)
    if issues:
        print("\n⚠ Validation warnings:")
        for i in issues:
            print(f"  • {i}")
    else:
        print("✓ All required columns present")

    print("\nColumn summary:")
    for col in df.columns:
        n_null = df[col].isna().sum()
        dtype  = str(df[col].dtype)
        print(f"  {col:<35} {dtype:<12} nulls={n_null}")

    return dst


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        default="/mnt/user-data/uploads/Astram_event_data_anonymized_-_Astram_event_data_anonymizedb40ac87.csv",
        help="Path to the raw CSV file"
    )
    args = parser.parse_args()
    prepare(args.src)
