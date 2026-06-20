"""
post_event_learning.py
Aggregates closed events into knowledge base and supports incremental retraining.
"""

import os, sys, json
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.preprocessing import load_and_clean, engineer_features

MODELS_DIR          = os.path.join(os.path.dirname(__file__), "../models")
LEARNING_DIR        = os.path.join(os.path.dirname(__file__), "../data/learning")
KNOWLEDGE_BASE_PATH = os.path.join(LEARNING_DIR, "knowledge_base.json")
os.makedirs(LEARNING_DIR, exist_ok=True)


def load_knowledge_base() -> dict:
    if os.path.exists(KNOWLEDGE_BASE_PATH):
        with open(KNOWLEDGE_BASE_PATH) as f:
            return json.load(f)
    return {"version": 1, "last_updated": None,
            "event_stats": {}, "zone_stats": {}, "corridor_stats": {},
            "model_versions": [], "total_events": 0}


def save_knowledge_base(kb: dict):
    kb["last_updated"] = datetime.now(timezone.utc).isoformat()
    with open(KNOWLEDGE_BASE_PATH, "w") as f:
        json.dump(kb, f, indent=2, default=str)


def extract_learnings(df: pd.DataFrame) -> dict:
    """Compute per-cause, per-zone, per-corridor stats from closed events."""
    closed = df[df["status"].isin(["closed", "resolved"])].copy()
    # Use only traffic-realistic durations (< 24 hrs)
    closed_dur = closed[closed["duration_min"].notna() &
                        (closed["duration_min"] > 0) &
                        (closed["duration_min"] < 1440)]

    def agg(group_col: str) -> dict:
        stats = {}
        for key, grp in closed_dur.groupby(group_col):
            d = grp["duration_min"]
            stats[str(key)] = {
                "count":               int(len(grp)),
                "avg_duration_min":    round(float(d.mean()), 1),
                "median_duration_min": round(float(d.median()), 1),
                "p90_duration_min":    round(float(d.quantile(0.9)), 1),
                "high_priority_pct":   round(float((grp["priority"] == "High").mean() * 100), 1),
                "road_closure_pct":    round(float(grp["requires_road_closure"].mean() * 100), 1),
                "avg_manpower":        round(float(grp["recommended_manpower"].mean()), 1),
                "peak_hour_pct":       round(float(grp.get("is_peak_hour", pd.Series(0, index=grp.index)).mean() * 100), 1),
            }
        return stats

    return {
        "event_stats":    agg("event_cause"),
        "zone_stats":     agg("zone"),
        "corridor_stats": agg("corridor"),
        "total_events":   int(len(closed_dur)),
    }


def incremental_retrain(data_path: str) -> str:
    """Retrain both models using the EXACT SAME pipeline as
    models/train_forecast_model.py (quantile-balanced severity labels,
    raw-scale target-encoded duration regressor). This used to be a
    separate, divergent implementation with its own fixed-bin severity
    labels and a log1p-transformed regressor evaluated without bias
    correction -- i.e. it would silently re-introduce the exact bug that
    was fixed in train_forecast_model.py every time the feedback loop ran.
    Delegating to one shared function means a future fix only has to be
    made once."""
    print("[PostEvent] Retraining models via the shared training pipeline …")
    from models.train_forecast_model import train as run_training
    metrics = run_training(data_path=data_path, verbose=True)
    print(f"[PostEvent] Retrained. Classifier macro-F1={metrics['cv_classifier_macro_f1_mean']:.3f}  "
          f"Regressor R²={metrics['cv_regressor_r2_mean']:+.3f}")
    tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return tag, metrics


def generate_report(kb: dict, output_path: str = None) -> str:
    lines = [
        "# ASTRAM — Post-Event Learning Report",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total events analysed: {kb.get('total_events', 'N/A')}",
        "",
        "## Event-Cause Insights",
        "| Cause | Count | Avg Duration (min) | Median Duration | P90 Duration | High-Priority % | Avg Manpower |",
        "|-------|-------|--------------------|-----------------|--------------|-----------------|--------------|",
    ]
    for cause, s in sorted(kb.get("event_stats", {}).items(), key=lambda x: x[1]["count"], reverse=True):
        lines.append(
            f"| {cause} | {s['count']} | {s['avg_duration_min']} | "
            f"{s.get('median_duration_min','N/A')} | {s['p90_duration_min']} | "
            f"{s['high_priority_pct']}% | {s['avg_manpower']} |"
        )

    lines += ["", "## Zone Insights",
              "| Zone | Count | Avg Duration (min) | Road-Closure % | High-Priority % |",
              "|------|-------|--------------------|----------------|-----------------|"]
    for zone, s in sorted(kb.get("zone_stats", {}).items(), key=lambda x: x[1]["count"], reverse=True)[:15]:
        lines.append(
            f"| {zone} | {s['count']} | {s['avg_duration_min']} | "
            f"{s.get('road_closure_pct',0)}% | {s['high_priority_pct']}% |"
        )

    lines += ["", "## Corridor Insights",
              "| Corridor | Count | Avg Duration (min) | High-Priority % |",
              "|----------|-------|--------------------|-----------------|"]
    for corr, s in sorted(kb.get("corridor_stats", {}).items(), key=lambda x: x[1]["count"], reverse=True)[:15]:
        lines.append(f"| {corr} | {s['count']} | {s['avg_duration_min']} | {s['high_priority_pct']}% |")

    lines += ["", "## Model Version History"]
    for v in kb.get("model_versions", []):
        lines.append(f"- {v}")
    if not kb.get("model_versions"):
        lines.append("- No retraining cycles recorded yet.")

    report = "\n".join(lines)
    path   = output_path or os.path.join(LEARNING_DIR, "learning_report.md")
    with open(path, "w") as f:
        f.write(report)
    print(f"[PostEvent] Report saved → {path}")
    return report


def run_post_event_pipeline(data_path: str, retrain: bool = False):
    print("=" * 60)
    print("  Post-Event Learning Pipeline")
    print("=" * 60)

    df = load_and_clean(data_path)
    df = engineer_features(df)

    learnings = extract_learnings(df)
    kb = load_knowledge_base()
    kb.update(learnings)

    if retrain:
        tag, metrics = incremental_retrain(data_path)
        kb.setdefault("model_versions", []).append(
            f"v{len(kb['model_versions'])+1} — {tag} | events={len(df)} | "
            f"clf_macroF1={metrics['cv_classifier_macro_f1_mean']:.3f} | "
            f"reg_R2={metrics['cv_regressor_r2_mean']:+.3f}"
        )

    save_knowledge_base(kb)
    generate_report(kb)
    print("[PostEvent] Pipeline complete ✓")
    return kb


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",    default="data/events.csv")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    run_post_event_pipeline(args.data, retrain=args.retrain)
