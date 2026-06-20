"""
recommendations.py — Recommendation engine using the trained models, with
two structural additions over the original version:

  1. Optional LIVE DATA integration (utils/live_data.py): if the caller
     passes use_live_data=True (and the relevant API keys are configured in
     the deployment environment), weather/traffic/CCTV signals adjust the
     manpower recommendation and can escalate severity. Always safe to call
     even with zero external connectivity -- degrades to "no adjustment".

  2. TRULY OPTIMIZED multi-event allocation (models/optimizer.py):
     recommend() still answers "what does this one event need in
     isolation" (rule + ML based, same as before). recommend_batch() is new:
     given several concurrent events and a FIXED city-wide manpower/
     barricade budget, it solves an ILP that decides who gets what when
     there isn't enough to fully satisfy everyone -- the real-world
     situation a single-event rule can never represent.
"""

import os, sys, json
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.preprocessing import (
    engineer_features, apply_encoders,
    MANPOWER_MAP, BARRICADE_MAP, ROAD_CLOSURE_CAUSES,
    REGRESSOR_NUMERIC_FEATURES, REGRESSOR_TE_COLS,
)
from utils.live_data import LiveContextProvider, severity_adjustment_from_live_context
from models.optimizer import EventResourceRequest, optimize_allocation, allocation_summary
from models.duration_model import BlendedDurationRegressor  # noqa: F401 -- required for joblib.load to resolve the class

MODELS_DIR          = os.path.join(os.path.dirname(__file__), "../models")
LEARNING_DIR        = os.path.join(os.path.dirname(__file__), "../data/learning")
KNOWLEDGE_BASE_PATH = os.path.join(LEARNING_DIR, "knowledge_base.json")

DIVERSION_TEMPLATES = {
    "Tumkur Road":    {"description":"Divert via Chord Road → Rajajinagar → Vijayanagar",
                       "alt_routes":["Chord Road","Rajajinagar 4th Block","Vijayanagar Main Road"]},
    "Mysore Road":    {"description":"Divert via NICE Road → Kanakapura Road or Banashankari",
                       "alt_routes":["NICE Road (South)","Kanakapura Road","Banashankari 3rd Stage"]},
    "Bellary Road 1": {"description":"Divert via Hebbal Flyover → Kogilu Cross → Yelahanka",
                       "alt_routes":["Hebbal Flyover","Kogilu Main Road","Yelahanka New Town Road"]},
    "Bellary Road 2": {"description":"Divert via Nagawara Junction → HBR Layout → Kalyan Nagar",
                       "alt_routes":["Nagawara Main Road","HBR Layout 1st Stage","Kalyan Nagar Ring Road"]},
    "Hosur Road":     {"description":"Divert via Silk Board → BTM Layout → Bannerghatta Road",
                       "alt_routes":["BTM Layout 2nd Stage","Bannerghatta Main Road","Koramangala 8th Block"]},
    "Old Madras Road":{"description":"Divert via Byappanahalli → ITPL Road → Whitefield",
                       "alt_routes":["Byappanahalli Main Road","ITPL Road","Whitefield Main Road"]},
    "ORR North 1":    {"description":"Divert via Hebbal → Wind Tunnel Road → Outer Ring Road West",
                       "alt_routes":["Wind Tunnel Road","Outer Ring Road West","Hebbal Fly-over"]},
    "ORR East 1":     {"description":"Divert via Marathahalli Bridge → HAL Airport Road",
                       "alt_routes":["Marathahalli Bridge","HAL Airport Road","Domlur Flyover"]},
    "Magadi Road":    {"description":"Divert via Chord Road → Rajajinagar or Vijayanagar",
                       "alt_routes":["Chord Road","Rajajinagar Main Road","Vijayanagar Arch"]},
    "Non-corridor":   {"description":"Use nearest alternative local streets per on-site assessment",
                       "alt_routes":["Local street network — assess on-site"]},
}
DEFAULT_DIVERSION = {"description":"Divert via nearest alternate arterial road",
                     "alt_routes":["Alternate arterial road (on-site assessment required)"]}

_live_provider = LiveContextProvider()


def _load_classifier():
    clf   = joblib.load(os.path.join(MODELS_DIR, "impact_classifier.pkl"))
    enc   = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
    sc    = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    clf_te_path = os.path.join(MODELS_DIR, "target_encoder_clf.pkl")
    clf_te = joblib.load(clf_te_path) if os.path.exists(clf_te_path) else None
    with open(os.path.join(MODELS_DIR, "feature_names.txt")) as f:
        feat = f.read().strip().split("\n")
    return clf, enc, sc, feat, clf_te


def _load_regressor():
    reg_path = os.path.join(MODELS_DIR, "duration_regressor.pkl")
    te_path  = os.path.join(MODELS_DIR, "target_encoder_reg.pkl")
    fn_path  = os.path.join(MODELS_DIR, "feature_names_reg.txt")
    if not all(os.path.exists(p) for p in [reg_path, te_path, fn_path]):
        return None, None, None
    reg = joblib.load(reg_path)
    te  = joblib.load(te_path)
    with open(fn_path) as f:
        feat = f.read().strip().split("\n")
    return reg, te, feat


def _load_kb():
    if os.path.exists(KNOWLEDGE_BASE_PATH):
        with open(KNOWLEDGE_BASE_PATH) as f:
            return json.load(f)
    return {}


def _load_cfg():
    p = os.path.join(MODELS_DIR, "model_config.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _build_regressor_features(row_engineered: pd.DataFrame, te, feat_order: list) -> pd.DataFrame:
    """row_engineered must already have gone through engineer_features()."""
    X_num = row_engineered[[c for c in REGRESSOR_NUMERIC_FEATURES if c in row_engineered.columns]].copy()
    for c in REGRESSOR_NUMERIC_FEATURES:
        if c not in X_num.columns:
            X_num[c] = 0
    X_num = X_num[REGRESSOR_NUMERIC_FEATURES].reset_index(drop=True)

    X_cat = row_engineered[REGRESSOR_TE_COLS].astype(str).reset_index(drop=True)
    X_te  = te.transform(X_cat)
    X_te_df = pd.DataFrame(X_te, columns=te.get_feature_names())

    X_full = pd.concat([X_num, X_te_df], axis=1)
    for fn in feat_order:
        if fn not in X_full.columns:
            X_full[fn] = 0
    return X_full[feat_order]


def recommend(event_input: dict, use_ml: bool = True, use_live_data: bool = False) -> dict:
    kb       = _load_kb()
    cfg      = _load_cfg()
    cause    = event_input.get("event_cause", "others")
    priority = event_input.get("priority", "Low")
    corridor = event_input.get("corridor", "Non-corridor")
    zone     = event_input.get("zone", "unknown")
    needs_rc = bool(event_input.get("requires_road_closure", False))

    row = pd.DataFrame([event_input])
    if "start_datetime" not in row.columns or pd.isna(row["start_datetime"].iloc[0]):
        row["start_datetime"] = datetime.now(timezone.utc).isoformat()
    row["start_datetime"]       = pd.to_datetime(row["start_datetime"], format="mixed", utc=True, errors="coerce")
    row["requires_road_closure"] = needs_rc
    row = engineer_features(row)

    is_peak  = int(row["is_peak_hour"].iloc[0])

    # ── Impact forecast ──────────────────────────────────────────
    impact_level = "Medium"
    confidence   = "Rule-based"
    est_duration = None

    if use_ml and os.path.exists(os.path.join(MODELS_DIR, "impact_classifier.pkl")):
        try:
            clf, encoders, scaler, feat_names, clf_te = _load_classifier()
            row_enc = apply_encoders(row, encoders)
            # Add TE features if the encoder was saved during training
            if clf_te is not None:
                te_mat = clf_te.transform(row_enc[REGRESSOR_TE_COLS].astype(str))
                for i, tc in enumerate(REGRESSOR_TE_COLS):
                    row_enc[tc + "_te"] = te_mat[:, i]
            # Add OOF duration meta-feature (at inference: use the saved regressor's prediction)
            if os.path.exists(os.path.join(MODELS_DIR, "clf_uses_oof_dur.flag")):
                try:
                    reg, te_reg, feat_reg = _load_regressor()
                    if reg is not None:
                        X_r = _build_regressor_features(row_enc, te_reg, feat_reg)
                        dur_pred = float(reg.predict(X_r.values)[0])
                        row_enc["oof_dur_pred"] = dur_pred
                        # rank is not meaningful for a single event — use cause-level percentile proxy
                        row_enc["oof_dur_rank"] = 0.5  # neutral, conservative default
                except Exception:
                    row_enc["oof_dur_pred"] = 54.0  # global mean fallback
                    row_enc["oof_dur_rank"] = 0.5
            X = row_enc[[c for c in feat_names if c in row_enc.columns]].fillna(0)
            for fn in feat_names:
                if fn not in X.columns: X[fn] = 0
            X = X[feat_names]
            X_sc = scaler.transform(X)

            impact_level = clf.predict(X_sc)[0]
            proba        = clf.predict_proba(X_sc)[0]
            confidence   = f"ML ({round(float(max(proba))*100,1)}%)"
        except Exception as e:
            print(f"[recommend] Classifier error: {e}")

    if use_ml:
        try:
            reg, te, feat_reg = _load_regressor()
            if reg is not None:
                X_r = _build_regressor_features(row, te, feat_reg)
                est_duration = round(float(reg.predict(X_r.values)[0]), 1)
        except Exception as e:
            print(f"[recommend] Regressor error: {e}")

    # Rule-based fallback for impact
    if confidence == "Rule-based":
        score = (priority=="High")*2 + int(needs_rc)*3 + is_peak + (cause in {"public_event","procession","protest","congestion"})
        impact_level = "Critical" if score>=6 else "High" if score>=4 else "Medium" if score>=2 else "Low"

    # Duration fallback from KB
    if est_duration is None:
        cs = kb.get("event_stats",{}).get(cause,{})
        est_duration = cs.get("median_duration_min", cs.get("avg_duration_min", 60))

    # ── Live data adjustment (optional) ─────────────────────────
    live_context = None
    live_adjustment = {"manpower_bonus": 0, "escalate_severity": False, "reasons": []}
    if use_live_data:
        lat = event_input.get("latitude")
        lon = event_input.get("longitude")
        if lat is not None and lon is not None:
            live_context = _live_provider.get_context(lat, lon)
            live_adjustment = severity_adjustment_from_live_context(live_context)
            if live_adjustment["escalate_severity"]:
                order = ["Low", "Medium", "High", "Critical"]
                cur = order.index(impact_level) if impact_level in order else 1
                impact_level = order[min(cur + 1, len(order) - 1)]

    # ── Manpower ──────────────────────────────────────────────
    base_mp = MANPOWER_MAP.get(cause, 2)
    bonus   = (2 if is_peak else 0) + (1 if priority=="High" else 0)
    manpower = base_mp + bonus
    kb_mp = kb.get("event_stats",{}).get(cause,{}).get("avg_manpower")
    if kb_mp: manpower = max(manpower, round(kb_mp + bonus))
    manpower += live_adjustment["manpower_bonus"]

    crowd = 2 if cause in {"public_event","procession","protest"} else 0
    cmd   = 1 if manpower >= 5 else 0
    tm    = max(1, manpower - crowd - cmd)

    manpower_rec = {
        "total_officers": manpower,
        "base_requirement": base_mp,  # used by the multi-event optimizer as the "must-have minimum"
        "breakdown": {"traffic_management": tm, "crowd_control": crowd, "command_control": cmd},
        "deployment_timing": "Deploy 30 min before event" if event_input.get("event_type")=="planned" else "Deploy immediately",
        "notes": "Peak-hour bonus (+2) applied." if is_peak else "Standard deployment.",
    }

    # ── Barricading ───────────────────────────────────────────
    btype      = BARRICADE_MAP.get(cause, "Standard cautionary barricading")
    is_severe  = impact_level in {"High","Critical"}
    closure    = needs_rc or cause in ROAD_CLOSURE_CAUSES
    base_b     = 20 if closure else 8
    num_b      = base_b * (2 if is_severe else 1)
    signage    = ["Caution boards","Diversion arrows"]
    if closure:  signage.append("Road Closed ahead")
    if is_peak:  signage.append("Peak-hour advisory boards")

    barricade_rec = {
        "type": btype, "road_closure": closure,
        "num_barricades": num_b, "base_barricades": base_b,
        "signage": signage,
        "placement_notes": "Place 200m upstream on all approach lanes" if is_severe else "Place 100m upstream on primary lane",
    }

    # ── Diversion ─────────────────────────────────────────────
    div        = DIVERSION_TEMPLATES.get(corridor, DEFAULT_DIVERSION)
    div_needed = is_severe or closure
    addr       = event_input.get("address") or zone

    diversion_rec = {
        "primary_corridor": corridor,
        "diversion_needed": div_needed,
        "diversion_plan":   div["description"],
        "alternate_routes": div["alt_routes"],
        "advisory_message": f"Diversion in effect near {addr}. Use: {div['alt_routes'][0]}." if div_needed else "No diversion required.",
        "vms_message":      f"SLOW | EVENT AHEAD | USE {div['alt_routes'][0].upper()}" if div_needed else "",
    }

    # ── KB insights ───────────────────────────────────────────
    kb_insights = {}
    cs = kb.get("event_stats",{}).get(cause)
    if cs:
        kb_insights["historical_cause"] = {
            "total_past_events":     cs["count"],
            "avg_duration_min":      cs["avg_duration_min"],
            "median_duration_min":   cs.get("median_duration_min", cs["avg_duration_min"]),
            "p90_duration_min":      cs["p90_duration_min"],
            "high_priority_pct":     cs["high_priority_pct"],
            "avg_manpower_deployed": cs.get("avg_manpower", base_mp),
        }
    zs = kb.get("zone_stats",{}).get(zone)
    if zs:
        kb_insights["historical_zone"] = {
            "total_events_in_zone": zs["count"],
            "avg_duration_min":     zs["avg_duration_min"],
        }

    result = {
        "impact_forecast":          impact_level,
        "estimated_duration_min":   est_duration,
        "confidence":               confidence,
        "manpower_recommendation":  manpower_rec,
        "barricade_recommendation": barricade_rec,
        "diversion_recommendation": diversion_rec,
        "knowledge_base_insights":  kb_insights,
    }
    if use_live_data:
        result["live_context"] = live_context
        result["live_adjustment"] = live_adjustment
    return result


def recommend_batch(events: list, total_manpower: int, total_barricades: int,
                     use_ml: bool = True, use_live_data: bool = False) -> dict:
    """Score each concurrent event independently (same as recommend()), then
    run the ILP optimizer to decide actual allocation under a shared,
    limited resource pool. This is the 'truly optimized' multi-event layer
    -- recommend() alone has no notion that ten events might be competing
    for the same 40 officers at once."""
    per_event = []
    requests = []
    for ev in events:
        event_id = str(ev.get("event_id") or ev.get("id") or f"evt_{len(requests)}")
        rec = recommend(ev, use_ml=use_ml, use_live_data=use_live_data)
        per_event.append({"event_id": event_id, "input": ev, "recommendation": rec})
        mp = rec["manpower_recommendation"]
        br = rec["barricade_recommendation"]
        requests.append(EventResourceRequest(
            event_id=event_id,
            severity=rec["impact_forecast"],
            base_manpower=mp["base_requirement"],
            ideal_manpower=mp["total_officers"],
            base_barricades=br["base_barricades"],
            ideal_barricades=br["num_barricades"],
            label=ev.get("address") or ev.get("event_cause", event_id),
        ))

    allocation = optimize_allocation(requests, total_manpower, total_barricades)
    summary = allocation_summary(allocation, total_manpower, total_barricades)

    alloc_by_id = {a.event_id: a for a in allocation}
    for entry in per_event:
        a = alloc_by_id.get(entry["event_id"])
        if a:
            entry["optimized_allocation"] = {
                "allocated_manpower": a.allocated_manpower,
                "manpower_fulfillment_pct": a.manpower_fulfillment_pct,
                "allocated_barricades": a.allocated_barricades,
                "barricade_fulfillment_pct": a.barricade_fulfillment_pct,
                "baseline_met": a.baseline_met,
            }

    return {"events": per_event, "allocation_summary": summary}
