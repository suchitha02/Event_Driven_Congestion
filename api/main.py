"""
main.py — FastAPI backend for ASTRAM Event-Driven Congestion System
Run: python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os, sys, json
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from models.recommendations import recommend, recommend_batch
from utils.live_data import LiveContextProvider, severity_adjustment_from_live_context

DATA_PATH    = os.path.join(os.path.dirname(__file__), "../data/events.csv")
LEARNING_DIR = os.path.join(os.path.dirname(__file__), "../data/learning")
KB_PATH      = os.path.join(LEARNING_DIR, "knowledge_base.json")

app = FastAPI(
    title="ASTRAM — Event-Driven Congestion API",
    description="Forecast traffic impact & generate manpower/barricade/diversion plans.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ──────────────────────────────────────────────────────────

class EventInput(BaseModel):
    event_type:            str   = Field("unplanned", example="planned")
    event_cause:           str   = Field(..., example="public_event")
    priority:              str   = Field("High", example="High")
    corridor:              str   = Field("Mysore Road", example="Mysore Road")
    zone:                  str   = Field("West Zone 1", example="West Zone 1")
    junction:              Optional[str] = None
    latitude:              float = Field(..., example=12.915)
    longitude:             float = Field(..., example=77.500)
    address:               Optional[str] = None
    start_datetime:        Optional[str] = None
    requires_road_closure: bool  = False
    event_id:              Optional[str] = None
    use_live_data:          bool = Field(
        False, description="If true, fetch live weather/traffic/CCTV context (requires "
                            "OPENWEATHER_API_KEY / TOMTOM_API_KEY / CCTV_GATEWAY_URL env vars "
                            "in the deployment) and use it to adjust the recommendation."
    )

class LearnRequest(BaseModel):
    retrain_model: bool = False

class FeedbackInput(BaseModel):
    event_id:            str
    actual_duration_min: Optional[float] = None
    actual_manpower:     Optional[int]   = None
    outcome_notes:       Optional[str]   = None

class OptimizeRequest(BaseModel):
    events:            list[EventInput] = Field(..., description="Concurrent events competing for the same resource pool.")
    total_manpower:    int = Field(..., example=40, description="Total officers available city-wide right now.")
    total_barricades:  int = Field(..., example=150, description="Total barricades available city-wide right now.")


# ── Background task ──────────────────────────────────────────────────────────

def _run_learning(retrain: bool):
    try:
        from models.post_event_learning import run_post_event_pipeline
        run_post_event_pipeline(DATA_PATH, retrain=retrain)
    except Exception as e:
        print(f"[bg_learn] Error: {e}")


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.post("/predict")
def predict(event: EventInput):
    """Full recommendation pipeline for a single event."""
    try:
        payload = event.model_dump()
        use_live = payload.pop("use_live_data", False)
        result = recommend(payload, use_live_data=use_live)
        return {"success": True, "event": payload, "recommendations": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/optimize")
def optimize(req: OptimizeRequest):
    """
    Multi-event resource allocation.

    /predict answers "what does THIS event need", independent of any other
    event happening at the same time. /optimize is the layer that matters
    when several events are competing for the same finite city-wide pool of
    officers/barricades at once: it scores every event, then solves an ILP
    that decides who gets what so the total severity-weighted coverage is
    maximized under the stated budget -- rather than just naively summing
    each event's independent ask (which can demand far more than the city
    actually has on duty).
    """
    try:
        events_payload = []
        for ev in req.events:
            d = ev.model_dump()
            d.pop("use_live_data", None)
            events_payload.append(d)
        result = recommend_batch(
            events_payload,
            total_manpower=req.total_manpower,
            total_barricades=req.total_barricades,
        )
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/live-context")
def live_context(latitude: float, longitude: float):
    """
    Fetch live weather/traffic/CCTV context for a location and show the
    severity/manpower adjustment it would trigger. Requires
    OPENWEATHER_API_KEY / TOMTOM_API_KEY / CCTV_GATEWAY_URL to be set in the
    deployment environment -- without them this still returns a valid
    response with available=False per source, so it's always safe to call.
    """
    provider = LiveContextProvider()
    ctx = provider.get_context(latitude, longitude)
    adjustment = severity_adjustment_from_live_context(ctx)
    return {"success": True, "live_context": ctx, "would_apply_adjustment": adjustment}


@app.post("/learn")
def trigger_learning(req: LearnRequest, background_tasks: BackgroundTasks):
    """Trigger post-event learning pipeline asynchronously."""
    background_tasks.add_task(_run_learning, req.retrain_model)
    return {"success": True,
            "message": "Learning pipeline triggered in background.",
            "retrain": req.retrain_model}


@app.get("/events/summary")
def events_summary():
    """Aggregate statistics from the knowledge base."""
    if not os.path.exists(KB_PATH):
        raise HTTPException(status_code=404,
                            detail="Knowledge base not found. POST /learn first.")
    with open(KB_PATH) as f:
        kb = json.load(f)
    return {
        "total_events":   kb.get("total_events", 0),
        "last_updated":   kb.get("last_updated"),
        "event_stats":    kb.get("event_stats", {}),
        "zone_stats":     kb.get("zone_stats", {}),
        "corridor_stats": kb.get("corridor_stats", {}),
        "model_versions": kb.get("model_versions", []),
    }


@app.get("/events/causes")
def list_causes():
    from utils.preprocessing import MANPOWER_MAP, BARRICADE_MAP
    return [
        {"cause": k, "default_manpower": v,
         "barricade_type": BARRICADE_MAP.get(k, "Standard")}
        for k, v in MANPOWER_MAP.items()
    ]


@app.get("/events/corridors")
def list_corridors():
    from models.recommendations import DIVERSION_TEMPLATES
    return [
        {"corridor": k,
         "diversion_plan": v["description"],
         "alt_routes": v["alt_routes"]}
        for k, v in DIVERSION_TEMPLATES.items()
    ]


@app.post("/feedback")
def submit_feedback(fb: FeedbackInput):
    """Record post-event officer feedback for future learning."""
    os.makedirs(LEARNING_DIR, exist_ok=True)
    feedback_path = os.path.join(LEARNING_DIR, "feedback_log.jsonl")
    entry = {**fb.model_dump(),
             "submitted_at": datetime.now(timezone.utc).isoformat()}
    with open(feedback_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return {"success": True,
            "message": "Feedback recorded. Will be used in next learning cycle."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
