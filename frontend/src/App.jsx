import { useState } from "react";
import Icon from "./icons";

const API_BASE = "http://localhost:8000";

const CAUSES = [
  "vehicle_breakdown","accident","congestion","public_event","procession",
  "construction","water_logging","tree_fall","pot_holes","road_conditions",
  "protest","vip_movement","others","Debris","Fog / Low Visibility"
];
const CORRIDORS = [
  "Mysore Road","Bellary Road 1","Bellary Road 2","Tumkur Road","Hosur Road",
  "Old Madras Road","ORR North 1","ORR East 1","Magadi Road","Non-corridor"
];
const ZONES = [
  "Central Zone 1","Central Zone 2","North Zone 1","North Zone 2",
  "South Zone 1","South Zone 2","East Zone 1","East Zone 2",
  "West Zone 1","West Zone 2"
];

// ── Design tokens ─────────────────────────────────────────────────────────
const SANS = "'Inter', system-ui, sans-serif";
const MONO = "'IBM Plex Mono', ui-monospace, 'SF Mono', monospace";

const T = {
  bg: "#eef1f6",
  surface: "#ffffff",
  surfaceAlt: "#f7f8fb",
  border: "#e3e7ef",
  borderStrong: "#d6dbe6",
  ink: "#161a23",
  inkSoft: "#5b6472",
  inkFaint: "#8b93a3",
  brand: "#4338ca",
  brandDeep: "#1e1b4b",
  brandSoft: "#eef0fd",
  success: "#15803d",
  successSoft: "#ecfdf3",
  successBorder: "#bbf0cf",
  warning: "#b45309",
  warningSoft: "#fef3e2",
  warningBorder: "#fbd9a5",
  danger: "#dc2626",
  dangerSoft: "#fef2f2",
  dangerBorder: "#fbcaca",
  teal: "#0e7490",
  tealSoft: "#ecfeff",
  tealBorder: "#a5e4ef",
  violet: "#7c3aed",
  violetSoft: "#f5f3ff",
  violetBorder: "#ddd3fb",
};

const IMPACT_COLOR = {
  Low: "#15803d", Medium: "#b45309", High: "#dc2626", Critical: "#7c3aed"
};
const IMPACT_BG = {
  Low: "#ecfdf3", Medium: "#fef3e2", High: "#fef2f2", Critical: "#f5f3ff"
};
const IMPACT_ICON = {
  Low: "checkCircle", Medium: "alertTriangle", High: "alertTriangle", Critical: "xCircle"
};

// ── Shared primitives ────────────────────────────────────────────────────

function Badge({ label, color, bg }) {
  return (
    <span style={{
      background: bg, color, fontWeight: 700, borderRadius: 6,
      padding: "3px 12px", fontSize: 13, letterSpacing: 0.3
    }}>{label}</span>
  );
}

function Card({ title, icon, accent = T.brand, accentSoft = T.brandSoft, children }) {
  return (
    <div style={{
      background: T.surface, borderRadius: 14, padding: "22px 24px",
      border: `1px solid ${T.border}`, borderTop: `3px solid ${accent}`,
      boxShadow: "0 1px 2px rgba(15,23,42,0.04), 0 10px 24px -16px rgba(15,23,42,0.18)",
      marginBottom: 16
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 16 }}>
        {icon && (
          <span style={{
            width: 28, height: 28, borderRadius: 8, background: accentSoft, color: accent,
            display: "inline-flex", alignItems: "center", justifyContent: "center", flexShrink: 0
          }}>
            <Icon name={icon} size={15} strokeWidth={2} />
          </span>
        )}
        <div style={{ fontWeight: 700, fontSize: 14.5, color: T.ink, letterSpacing: -0.1 }}>{title}</div>
      </div>
      {children}
    </div>
  );
}

function Chip({ label, value, color = T.brand }) {
  return (
    <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 7 }}>
      <span style={{ color: T.inkSoft, fontSize: 12.5, minWidth: 162 }}>{label}</span>
      <span style={{ fontWeight: 600, color, fontSize: 13.5 }}>{value}</span>
    </div>
  );
}

function BoolStatus({ value, warnLabel = "Yes", okLabel = "No" }) {
  const positive = !value;
  const color = positive ? T.success : T.danger;
  const icon = positive ? "checkCircle" : "alertTriangle";
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 5, color, fontWeight: 700 }}>
      <Icon name={icon} size={14} strokeWidth={2.3} />
      {value ? warnLabel : okLabel}
    </span>
  );
}

function ImpactBanner({ level, duration, confidence }) {
  const col = IMPACT_COLOR[level] || T.brand;
  const bg  = IMPACT_BG[level]   || T.brandSoft;
  return (
    <div style={{
      background: bg, borderRadius: 14, padding: "18px 24px",
      border: `1px solid ${col}33`, marginBottom: 20, display: "flex",
      alignItems: "center", gap: 22, flexWrap: "wrap"
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <span style={{
          width: 34, height: 34, borderRadius: 10, background: T.surface, color: col,
          display: "inline-flex", alignItems: "center", justifyContent: "center", flexShrink: 0,
          boxShadow: "0 1px 2px rgba(15,23,42,0.08)"
        }}>
          <Icon name={IMPACT_ICON[level] || "alertTriangle"} size={18} strokeWidth={2} />
        </span>
        <div>
          <div style={{ fontSize: 11, fontWeight: 600, color: T.inkSoft, letterSpacing: 0.6 }}>PREDICTED IMPACT</div>
          <Badge label={level} color={col} bg={T.surface} />
        </div>
      </div>
      <div style={{ borderLeft: `1px solid ${col}33`, paddingLeft: 22 }}>
        <div style={{ fontSize: 11, fontWeight: 600, color: T.inkSoft, letterSpacing: 0.6 }}>EST. DURATION</div>
        <div style={{ fontFamily: MONO, fontWeight: 600, fontSize: 21, color: col }}>{duration} <span style={{ fontSize: 13 }}>min</span></div>
      </div>
      <div style={{ borderLeft: `1px solid ${col}33`, paddingLeft: 22 }}>
        <div style={{ fontSize: 11, fontWeight: 600, color: T.inkSoft, letterSpacing: 0.6 }}>CONFIDENCE</div>
        <div style={{ fontWeight: 600, fontSize: 14, color: T.ink, marginTop: 2 }}>{confidence}</div>
      </div>
    </div>
  );
}

function ManpowerCard({ data }) {
  const { total_officers, breakdown, notes } = data;
  return (
    <Card title="Manpower Deployment" icon="shield" accent={T.brand} accentSoft={T.brandSoft}>
      <div style={{ display: "flex", alignItems: "baseline", gap: 8, marginBottom: 14 }}>
        <span style={{ fontFamily: MONO, fontSize: 30, fontWeight: 600, color: T.brandDeep }}>{total_officers}</span>
        <span style={{ fontSize: 13, fontWeight: 600, color: T.inkSoft }}>officers required</span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginBottom: 12 }}>
        {Object.entries(breakdown).map(([k, v]) => v > 0 && (
          <div key={k} style={{
            background: T.surfaceAlt, border: `1px solid ${T.border}`, borderRadius: 10,
            padding: "9px 10px", textAlign: "center"
          }}>
            <div style={{ fontFamily: MONO, fontSize: 18, fontWeight: 600, color: T.brand }}>{v}</div>
            <div style={{ fontSize: 10.5, color: T.inkSoft, textTransform: "capitalize", marginTop: 2 }}>{k.replace(/_/g, " ")}</div>
          </div>
        ))}
      </div>
      <div style={{ fontSize: 12, color: T.inkFaint, fontStyle: "italic" }}>{notes}</div>
    </Card>
  );
}

function BarricadeCard({ data }) {
  const { type, road_closure, num_barricades, signage } = data;
  return (
    <Card title="Barricading Plan" icon="cone" accent={T.warning} accentSoft={T.warningSoft}>
      <Chip label="Type" value={type} color={T.warning} />
      <Chip label="Road Closure" value={<BoolStatus value={road_closure} />} />
      <Chip label="Barricades Required" value={<span style={{ fontFamily: MONO }}>{num_barricades} units</span>} color={T.ink} />
      <div style={{ marginTop: 12 }}>
        <div style={{ fontSize: 12, color: T.inkSoft, marginBottom: 6 }}>Signage required</div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {signage.map(s => (
            <span key={s} style={{
              background: T.warningSoft, color: T.warning, border: `1px solid ${T.warningBorder}`,
              borderRadius: 6, padding: "2px 10px", fontSize: 12, fontWeight: 600
            }}>{s}</span>
          ))}
        </div>
      </div>
    </Card>
  );
}

function DiversionCard({ data }) {
  const { diversion_needed, diversion_plan, alternate_routes, advisory_message, primary_corridor } = data;
  return (
    <Card title="Traffic Diversion Plan" icon="route" accent={T.teal} accentSoft={T.tealSoft}>
      <Chip label="Diversion Needed" value={<BoolStatus value={diversion_needed} />} />
      <Chip label="Corridor" value={primary_corridor} color={T.teal} />
      <div style={{ background: T.tealSoft, border: `1px solid ${T.tealBorder}`, borderRadius: 10, padding: "10px 14px", marginTop: 10, marginBottom: 12 }}>
        <div style={{ fontSize: 11.5, color: T.teal, fontWeight: 700, letterSpacing: 0.4, marginBottom: 4 }}>DIVERSION PLAN</div>
        <div style={{ fontSize: 13, color: T.ink }}>{diversion_plan}</div>
      </div>
      <div style={{ marginBottom: 10 }}>
        <div style={{ fontSize: 12, color: T.inkSoft, marginBottom: 6 }}>Alternate routes</div>
        {alternate_routes.map((r, i) => (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 5 }}>
            <Icon name="arrowRight" size={14} strokeWidth={2.2} style={{ color: T.teal, flexShrink: 0 }} />
            <span style={{ fontSize: 13, color: T.ink }}>{r}</span>
          </div>
        ))}
      </div>
      <div style={{
        background: T.warningSoft, border: `1px solid ${T.warningBorder}`,
        borderRadius: 10, padding: "10px 12px", fontSize: 12.5, color: "#7c4a0a",
        display: "flex", gap: 8, alignItems: "flex-start"
      }}>
        <Icon name="megaphone" size={15} strokeWidth={2} style={{ flexShrink: 0, marginTop: 1, color: T.warning }} />
        <span>{advisory_message}</span>
      </div>
    </Card>
  );
}

function KBInsightsCard({ data }) {
  if (!data || !Object.keys(data).length) return null;
  return (
    <Card title="Historical Insights" icon="book" accent={T.violet} accentSoft={T.violetSoft}>
      {data.historical_cause && (
        <div style={{ marginBottom: 14 }}>
          <div style={{ fontSize: 11.5, fontWeight: 700, color: T.violet, letterSpacing: 0.4, marginBottom: 8 }}>PAST EVENTS — SAME CAUSE</div>
          <Chip label="Total Past Events" value={data.historical_cause.total_past_events} color="#6d28d9" />
          <Chip label="Avg Duration" value={`${data.historical_cause.avg_duration_min} min`} color="#6d28d9" />
          <Chip label="P90 Duration" value={`${data.historical_cause.p90_duration_min} min`} color="#6d28d9" />
          <Chip label="High-Priority %" value={`${data.historical_cause.high_priority_pct}%`} color="#6d28d9" />
        </div>
      )}
      {data.historical_zone && (
        <div>
          <div style={{ fontSize: 11.5, fontWeight: 700, color: T.violet, letterSpacing: 0.4, marginBottom: 8 }}>ZONE HISTORY</div>
          <Chip label="Events in Zone" value={data.historical_zone.total_events_in_zone} color="#6d28d9" />
          <Chip label="Avg Duration" value={`${data.historical_zone.avg_duration_min} min`} color="#6d28d9" />
        </div>
      )}
    </Card>
  );
}

const FORM_STYLE = { display: "flex", flexDirection: "column", gap: 12 };
const INPUT = {
  border: `1px solid ${T.border}`, borderRadius: 8, padding: "9px 12px",
  fontSize: 13, outline: "none", width: "100%", background: T.surfaceAlt,
  color: T.ink, fontFamily: SANS
};
const LABEL = { fontSize: 11.5, fontWeight: 600, color: T.inkSoft, marginBottom: 4, letterSpacing: 0.2 };

export default function App() {
  const [form, setForm] = useState({
    event_type: "unplanned", event_cause: "vehicle_breakdown",
    priority: "High", corridor: "Mysore Road", zone: "West Zone 1",
    junction: "", latitude: "12.921", longitude: "77.645",
    address: "", start_datetime: "", requires_road_closure: false
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]   = useState(null);
  const [tab, setTab]       = useState("predict");
  const [learnRunning, setLearnRunning] = useState(false);
  const [learnStatus, setLearnStatus] = useState(null);
  const [summary, setSummary] = useState(null);
  const [summaryLoading, setSummaryLoading] = useState(false);

  const set = (k, v) => setForm(f => ({ ...f, [k]: v }));

  async function handlePredict(e) {
    e.preventDefault();
    setLoading(true); setError(null); setResult(null);
    try {
      const payload = {
        ...form,
        latitude: parseFloat(form.latitude),
        longitude: parseFloat(form.longitude),
      };
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      const data = await res.json();
      setResult(data.recommendations);
    } catch (err) {
      setError("Could not connect to API. Make sure the FastAPI server is running on port 8000.\n" + err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleLearn(retrain) {
    setLearnRunning(true);
    setLearnStatus(null);
    try {
      const res = await fetch(`${API_BASE}/learn`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ retrain_model: retrain })
      });
      const data = await res.json();
      setLearnStatus(data.message);
    } catch (err) {
      setLearnStatus("Error: " + err.message);
    } finally {
      setLearnRunning(false);
    }
  }

  async function handleSummary() {
    setSummaryLoading(true);
    try {
      const res = await fetch(`${API_BASE}/events/summary`);
      const data = await res.json();
      setSummary(data);
    } catch (err) {
      setSummary({ error: err.message });
    } finally {
      setSummaryLoading(false);
    }
  }

  const TABS = [
    { id: "predict", label: "Predict & Recommend", icon: "zap" },
    { id: "learn",   label: "Post-Event Learning",  icon: "cpu" },
    { id: "summary", label: "Summary Stats",         icon: "barChart" },
  ];

  return (
    <div style={{ minHeight: "100vh", background: T.bg, fontFamily: SANS }}>
      <style>{`
        @keyframes astram-spin { to { transform: rotate(360deg); } }
        .astram-spin { animation: astram-spin 0.85s linear infinite; }
        .astram-input:focus, .astram-select:focus {
          border-color: ${T.brand} !important;
          box-shadow: 0 0 0 3px ${T.brandSoft};
          background: ${T.surface} !important;
        }
        .astram-tab { transition: background 0.15s ease, color 0.15s ease; }
        .astram-tab:hover:not(.astram-tab-active) { background: #e7eaf1 !important; }
        .astram-btn { transition: filter 0.15s ease, transform 0.05s ease; }
        .astram-btn:hover:not(:disabled) { filter: brightness(1.06); }
        .astram-btn:active:not(:disabled) { transform: translateY(1px); }
        .astram-row:hover { background: ${T.surfaceAlt} !important; }
      `}</style>

      {/* Header */}
      <div style={{ background: `linear-gradient(135deg, ${T.brandDeep} 0%, #312e81 100%)`, padding: "22px 32px", color: "#fff" }}>
        <div style={{ maxWidth: 1100, margin: "0 auto", display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: 12 }}>
          <div>
            <div style={{ fontSize: 11, fontWeight: 600, color: "#a5b4fc", letterSpacing: 1.4, marginBottom: 8 }}>TRAFFIC OPERATIONS CONSOLE</div>
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <span style={{
                width: 32, height: 32, borderRadius: 9, background: "rgba(255,255,255,0.12)",
                display: "inline-flex", alignItems: "center", justifyContent: "center", color: "#c7d2fe"
              }}>
                <Icon name="trafficLight" size={18} strokeWidth={1.7} />
              </span>
              <div style={{ fontSize: 22, fontWeight: 800, letterSpacing: -0.4 }}>ASTRAM</div>
            </div>
            <div style={{ fontSize: 13, color: "#c7d0f5", marginTop: 4 }}>
              Event-Driven Congestion Management System
            </div>
          </div>
          <div style={{
            display: "inline-flex", alignItems: "center", gap: 6, color: "#c7d2fe",
            fontSize: 12, background: "rgba(255,255,255,0.08)", borderRadius: 999, padding: "5px 12px"
          }}>
            <Icon name="map" size={13} strokeWidth={2} />
            Bengaluru City
          </div>
        </div>
      </div>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "24px 16px" }}>
        {/* Tabs */}
        <div style={{ display: "flex", gap: 8, marginBottom: 24, background: T.surface, padding: 6, borderRadius: 12, border: `1px solid ${T.border}`, width: "fit-content" }}>
          {TABS.map(t => {
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                className={`astram-tab${active ? " astram-tab-active" : ""}`}
                onClick={() => { setTab(t.id); if (t.id === "summary") handleSummary(); }}
                style={{
                  display: "inline-flex", alignItems: "center", gap: 7,
                  padding: "8px 16px", borderRadius: 8, cursor: "pointer", fontWeight: 600,
                  fontSize: 13, border: "none", background: active ? T.brand : "transparent",
                  color: active ? "#fff" : T.inkSoft
                }}
              >
                <Icon name={t.icon} size={15} strokeWidth={2} />
                {t.label}
              </button>
            );
          })}
        </div>

        {/* ── PREDICT TAB ── */}
        {tab === "predict" && (
          <div style={{ display: "grid", gridTemplateColumns: "380px 1fr", gap: 24, alignItems: "start" }}>
            {/* Form */}
            <div style={{ background: T.surface, borderRadius: 14, padding: 24, border: `1px solid ${T.border}`, boxShadow: "0 1px 2px rgba(15,23,42,0.04), 0 10px 24px -16px rgba(15,23,42,0.18)" }}>
              <div style={{ fontWeight: 700, fontSize: 15.5, marginBottom: 18, color: T.brandDeep }}>Event Details</div>
              <form style={FORM_STYLE} onSubmit={handlePredict}>
                <div>
                  <div style={LABEL}>EVENT TYPE</div>
                  <select className="astram-select" style={INPUT} value={form.event_type} onChange={e => set("event_type", e.target.value)}>
                    <option value="unplanned">Unplanned</option>
                    <option value="planned">Planned</option>
                  </select>
                </div>
                <div>
                  <div style={LABEL}>EVENT CAUSE *</div>
                  <select className="astram-select" style={INPUT} value={form.event_cause} onChange={e => set("event_cause", e.target.value)}>
                    {CAUSES.map(c => <option key={c} value={c}>{c.replace(/_/g," ")}</option>)}
                  </select>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                  <div>
                    <div style={LABEL}>PRIORITY</div>
                    <select className="astram-select" style={INPUT} value={form.priority} onChange={e => set("priority", e.target.value)}>
                      <option value="High">High</option>
                      <option value="Low">Low</option>
                    </select>
                  </div>
                  <div>
                    <div style={LABEL}>ZONE</div>
                    <select className="astram-select" style={INPUT} value={form.zone} onChange={e => set("zone", e.target.value)}>
                      {ZONES.map(z => <option key={z}>{z}</option>)}
                    </select>
                  </div>
                </div>
                <div>
                  <div style={LABEL}>CORRIDOR</div>
                  <select className="astram-select" style={INPUT} value={form.corridor} onChange={e => set("corridor", e.target.value)}>
                    {CORRIDORS.map(c => <option key={c}>{c}</option>)}
                  </select>
                </div>
                <div>
                  <div style={LABEL}>JUNCTION (OPTIONAL)</div>
                  <input className="astram-input" style={INPUT} value={form.junction} onChange={e => set("junction", e.target.value)} placeholder="e.g. Silk Board" />
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                  <div>
                    <div style={LABEL}>LATITUDE</div>
                    <input className="astram-input" style={{ ...INPUT, fontFamily: MONO }} value={form.latitude} onChange={e => set("latitude", e.target.value)} />
                  </div>
                  <div>
                    <div style={LABEL}>LONGITUDE</div>
                    <input className="astram-input" style={{ ...INPUT, fontFamily: MONO }} value={form.longitude} onChange={e => set("longitude", e.target.value)} />
                  </div>
                </div>
                <div>
                  <div style={LABEL}>ADDRESS (OPTIONAL)</div>
                  <input className="astram-input" style={INPUT} value={form.address} onChange={e => set("address", e.target.value)} placeholder="Street address" />
                </div>
                <div>
                  <div style={LABEL}>START DATE/TIME (OPTIONAL)</div>
                  <input type="datetime-local" className="astram-input" style={INPUT} onChange={e => set("start_datetime", e.target.value ? e.target.value + ":00+00" : "")} />
                </div>
                <label style={{ display: "flex", alignItems: "center", gap: 8, cursor: "pointer", fontSize: 13, paddingTop: 2 }}>
                  <input type="checkbox" checked={form.requires_road_closure}
                    onChange={e => set("requires_road_closure", e.target.checked)} />
                  <span style={{ fontWeight: 600, color: T.ink }}>Requires Road Closure</span>
                </label>
                <button type="submit" disabled={loading} className="astram-btn" style={{
                  background: loading ? "#a5b4fc" : `linear-gradient(135deg, ${T.brand}, #4f46e5)`,
                  color: "#fff", border: "none", borderRadius: 9, padding: "11px 0",
                  fontSize: 14, fontWeight: 700, cursor: loading ? "not-allowed" : "pointer",
                  marginTop: 4, width: "100%", display: "inline-flex", alignItems: "center",
                  justifyContent: "center", gap: 8
                }}>
                  <Icon name={loading ? "spinner" : "zap"} size={16} strokeWidth={2.2} spin={loading} />
                  {loading ? "Analyzing…" : "Generate Recommendations"}
                </button>
              </form>
            </div>

            {/* Results */}
            <div>
              {error && (
                <div style={{
                  background: T.dangerSoft, border: `1px solid ${T.dangerBorder}`, borderRadius: 10,
                  padding: "12px 16px", color: T.danger, fontSize: 13, marginBottom: 16,
                  display: "flex", gap: 10, alignItems: "flex-start"
                }}>
                  <Icon name="alertTriangle" size={16} strokeWidth={2.1} style={{ flexShrink: 0, marginTop: 1 }} />
                  <span style={{ whiteSpace: "pre-wrap" }}>{error}</span>
                </div>
              )}
              {!result && !loading && !error && (
                <div style={{ textAlign: "center", color: T.inkFaint, marginTop: 60 }}>
                  <Icon name="trafficLight" size={48} strokeWidth={1.4} style={{ color: "#c7cce0" }} />
                  <div style={{ fontWeight: 600, marginTop: 14, color: T.inkSoft }}>Fill in event details and click Generate</div>
                  <div style={{ fontSize: 13, marginTop: 6 }}>
                    Impact forecast, manpower, barricading & diversion plans will appear here.
                  </div>
                </div>
              )}
              {loading && !result && (
                <div style={{ textAlign: "center", color: T.inkFaint, marginTop: 60 }}>
                  <Icon name="spinner" size={32} strokeWidth={1.8} spin style={{ color: T.brand }} />
                  <div style={{ fontWeight: 600, marginTop: 14, color: T.inkSoft }}>Generating recommendations…</div>
                </div>
              )}
              {result && (
                <>
                  <ImpactBanner
                    level={result.impact_forecast}
                    duration={result.estimated_duration_min}
                    confidence={result.confidence}
                  />
                  <ManpowerCard data={result.manpower_recommendation} />
                  <BarricadeCard data={result.barricade_recommendation} />
                  <DiversionCard data={result.diversion_recommendation} />
                  <KBInsightsCard data={result.knowledge_base_insights} />
                </>
              )}
            </div>
          </div>
        )}

        {/* ── LEARN TAB ── */}
        {tab === "learn" && (
          <div style={{ maxWidth: 600 }}>
            <Card title="Post-Event Learning Pipeline" icon="cpu" accent={T.violet} accentSoft={T.violetSoft}>
              <p style={{ color: T.inkSoft, fontSize: 13, marginBottom: 16, lineHeight: 1.6 }}>
                Run the learning pipeline to extract insights from all closed/resolved events
                and update the knowledge base. Optionally retrain the ML models.
              </p>
              <div style={{ display: "flex", gap: 12, marginBottom: 16, flexWrap: "wrap" }}>
                <button onClick={() => handleLearn(false)} disabled={learnRunning} className="astram-btn" style={{
                  background: T.violetSoft, color: "#6d28d9", border: `1px solid ${T.violetBorder}`,
                  borderRadius: 8, padding: "9px 18px", fontWeight: 600, cursor: learnRunning ? "not-allowed" : "pointer",
                  fontSize: 13, display: "inline-flex", alignItems: "center", gap: 7, opacity: learnRunning ? 0.6 : 1
                }}>
                  <Icon name="database" size={15} strokeWidth={2} />
                  Update Knowledge Base
                </button>
                <button onClick={() => handleLearn(true)} disabled={learnRunning} className="astram-btn" style={{
                  background: T.brand, color: "#fff", border: "none",
                  borderRadius: 8, padding: "9px 18px", fontWeight: 700, cursor: learnRunning ? "not-allowed" : "pointer",
                  fontSize: 13, display: "inline-flex", alignItems: "center", gap: 7, opacity: learnRunning ? 0.75 : 1
                }}>
                  <Icon name={learnRunning ? "spinner" : "refreshCw"} size={15} strokeWidth={2.1} spin={learnRunning} />
                  Retrain ML Models
                </button>
              </div>
              {learnStatus && (
                <div style={{
                  background: T.successSoft, border: `1px solid ${T.successBorder}`,
                  borderRadius: 8, padding: "10px 14px", color: T.success, fontSize: 13,
                  display: "flex", gap: 8, alignItems: "flex-start"
                }}>
                  <Icon name="checkCircle" size={15} strokeWidth={2.1} style={{ flexShrink: 0, marginTop: 1 }} />
                  <span>{learnStatus}</span>
                </div>
              )}
              <div style={{ marginTop: 20, padding: "14px 16px", background: T.surfaceAlt,
                borderRadius: 10, border: `1px solid ${T.border}` }}>
                <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 10, color: T.ink }}>
                  What the pipeline does
                </div>
                {[
                  "Aggregates all closed events by cause, zone, and corridor",
                  "Computes avg/median/P90 duration, manpower needs, road closure rates",
                  "Saves insights to the knowledge base (knowledge_base.json)",
                  "Optionally retrains the impact classifier and duration regressor",
                  "Generates a Markdown learning report",
                ].map((s, i) => (
                  <div key={i} style={{ display: "flex", gap: 10, marginBottom: 8, fontSize: 13, color: "#4b5563", alignItems: "flex-start" }}>
                    <span style={{
                      flexShrink: 0, width: 18, height: 18, borderRadius: "50%", background: T.violetSoft,
                      color: T.violet, fontFamily: MONO, fontSize: 10.5, fontWeight: 600,
                      display: "inline-flex", alignItems: "center", justifyContent: "center", marginTop: 1
                    }}>{i + 1}</span>
                    {s}
                  </div>
                ))}
              </div>
            </Card>
          </div>
        )}

        {/* ── SUMMARY TAB ── */}
        {tab === "summary" && (
          <div>
            {!summary && summaryLoading && (
              <div style={{ color: T.inkFaint, textAlign: "center", marginTop: 40, display: "flex", flexDirection: "column", alignItems: "center", gap: 10 }}>
                <Icon name="spinner" size={26} strokeWidth={1.8} spin style={{ color: T.brand }} />
                Loading…
              </div>
            )}
            {summary?.error && (
              <div style={{
                background: T.dangerSoft, border: `1px solid ${T.dangerBorder}`, borderRadius: 10,
                padding: 16, color: T.danger, display: "flex", gap: 10, alignItems: "flex-start"
              }}>
                <Icon name="alertTriangle" size={16} strokeWidth={2.1} style={{ flexShrink: 0, marginTop: 1 }} />
                <span>{summary.error} — Run the Learning Pipeline first.</span>
              </div>
            )}
            {summary && !summary.error && (
              <>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 16, marginBottom: 20 }}>
                  {[
                    { label: "Total Events Analysed", val: summary.total_events },
                    { label: "Event Cause Types", val: Object.keys(summary.event_stats || {}).length },
                    { label: "Zones Covered", val: Object.keys(summary.zone_stats || {}).length },
                  ].map(({ label, val }) => (
                    <div key={label} style={{
                      background: T.surface, borderRadius: 14, padding: "20px 22px",
                      border: `1px solid ${T.border}`, boxShadow: "0 1px 2px rgba(15,23,42,0.04), 0 10px 24px -16px rgba(15,23,42,0.18)",
                      textAlign: "center"
                    }}>
                      <div style={{ fontFamily: MONO, fontSize: 30, fontWeight: 600, color: T.brand }}>{val}</div>
                      <div style={{ fontSize: 11.5, color: T.inkSoft, marginTop: 6, letterSpacing: 0.3 }}>{label}</div>
                    </div>
                  ))}
                </div>
                <Card title="Event Cause Statistics" icon="barChart" accent={T.brand} accentSoft={T.brandSoft}>
                  <div style={{ overflowX: "auto" }}>
                    <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                      <thead>
                        <tr>
                          {["Cause","Count","Avg Duration (min)","P90 Duration","High-Priority %","Avg Manpower"].map(h => (
                            <th key={h} style={{ padding: "8px 12px", textAlign: "left",
                              fontWeight: 600, fontSize: 11, letterSpacing: 0.4, color: T.inkSoft,
                              borderBottom: `1.5px solid ${T.borderStrong}`, textTransform: "uppercase" }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(summary.event_stats || {})
                          .sort((a, b) => b[1].count - a[1].count)
                          .map(([cause, s]) => (
                            <tr key={cause} className="astram-row" style={{ borderBottom: `1px solid ${T.border}` }}>
                              <td style={{ padding: "8px 12px", fontWeight: 600, color: T.ink }}>{cause}</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.count}</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.avg_duration_min}</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.p90_duration_min}</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.high_priority_pct}%</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.avg_manpower}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
                <Card title="Zone Statistics" icon="map" accent="#0f9d62" accentSoft="#e9faf1">
                  <div style={{ overflowX: "auto" }}>
                    <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                      <thead>
                        <tr>
                          {["Zone","Count","Avg Duration (min)","Road Closure %"].map(h => (
                            <th key={h} style={{ padding: "8px 12px", textAlign: "left",
                              fontWeight: 600, fontSize: 11, letterSpacing: 0.4, color: T.inkSoft,
                              borderBottom: `1.5px solid ${T.borderStrong}`, textTransform: "uppercase" }}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(summary.zone_stats || {})
                          .sort((a, b) => b[1].count - a[1].count)
                          .map(([zone, s]) => (
                            <tr key={zone} className="astram-row" style={{ borderBottom: `1px solid ${T.border}` }}>
                              <td style={{ padding: "8px 12px", fontWeight: 600, color: T.ink }}>{zone}</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.count}</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.avg_duration_min}</td>
                              <td style={{ padding: "8px 12px", fontFamily: MONO }}>{s.road_closure_pct}%</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </Card>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
