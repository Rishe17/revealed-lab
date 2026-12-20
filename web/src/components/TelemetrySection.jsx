import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

const INTENT_COLORS = {
  date: "#10b981",
  friends: "#38bdf8",
  chat: "#f59e0b",
  multi: "#a78bfa",
  none: "#64748b",
};

function fmtPct(v) {
  return `${(Number(v || 0) * 100).toFixed(1)}%`;
}

export default function TelemetrySection({ telemetry, metadata }) {
  const [view, setView] = useState("intent");
  const byIntent = telemetry?.by_stated_intent || [];
  const bySentiment = telemetry?.sentiment_buckets || [];
  const scatter = telemetry?.scatter_sample || [];

  const posScatter = scatter.filter((d) => d.target === 1);
  const negScatter = scatter.filter((d) => d.target === 0);

  return (
    <section id="telemetry" className="scroll-mt-24 space-y-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div className="space-y-1.5">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-stated">
            01 · Stated vs. Revealed Telemetry
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-white md:text-3xl">
            Where static bios diverge from real behavior
          </h2>
          <p className="max-w-2xl text-sm text-slate-400">
            Observed across {metadata?.n_users?.toLocaleString()} anonymized Lovoo v3 profiles. Compare
            self-reported flirt intents and Hugging Face bio sentiment against actual in-app conversion
            (<span className="font-mono text-slate-300">kisses_per_visit</span>) and high-intent rate.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-800 bg-ink-900 p-1 text-xs font-medium">
          {[
            { id: "intent", label: "By Stated Intent" },
            { id: "sentiment", label: "By Bio Sentiment" },
            { id: "scatter", label: "Sentiment vs Conversion" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setView(tab.id)}
              className={`rounded-lg px-3 py-1.5 transition ${
                view === tab.id
                  ? "bg-slate-800 text-white shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <div className="lab-card p-5 lg:col-span-2">
          {view === "intent" && (
            <>
              <div className="mb-4 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    High-Intent Rate &amp; Online Activity by Stated Flirt Intent
                  </h3>
                  <p className="text-xs text-slate-400">
                    Self-declared profile flags vs. observed behavioral target rate
                  </p>
                </div>
              </div>
              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={byIntent} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey="intent"
                      stroke="#94a3b8"
                      fontSize={12}
                      tickFormatter={(v) => String(v).toUpperCase()}
                    />
                    <YAxis
                      stroke="#94a3b8"
                      fontSize={12}
                      tickFormatter={(v) => `${Math.round(v * 100)}%`}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0c1320",
                        borderColor: "#334155",
                        borderRadius: "0.75rem",
                        fontSize: "12px",
                      }}
                      formatter={(val, name) => [
                        name === "avg_kisses_per_visit" ? Number(val).toFixed(4) : fmtPct(val),
                        name === "high_intent_rate"
                          ? "High-Intent Rate"
                          : name === "online_rate"
                          ? "Online Rate"
                          : name,
                      ]}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar dataKey="high_intent_rate" name="High-Intent Rate" fill="#10b981" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="online_rate" name="Online Rate" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>
          )}

          {view === "sentiment" && (
            <>
              <div className="mb-4">
                <h3 className="text-sm font-semibold text-white">
                  Conversion Gap Across Hugging Face Bio Sentiment Buckets
                </h3>
                <p className="text-xs text-slate-400">
                  Polarity alone rarely separates high-intent behavioral outcomes cleanly
                </p>
              </div>
              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={bySentiment} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="bucket" stroke="#94a3b8" fontSize={12} />
                    <YAxis
                      stroke="#94a3b8"
                      fontSize={12}
                      tickFormatter={(v) => `${Math.round(v * 100)}%`}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0c1320",
                        borderColor: "#334155",
                        borderRadius: "0.75rem",
                        fontSize: "12px",
                      }}
                      formatter={(val, name) => [
                        fmtPct(val),
                        name === "high_intent_rate" ? "High-Intent Rate" : name,
                      ]}
                    />
                    <Bar dataKey="high_intent_rate" name="High-Intent Rate" radius={[6, 6, 0, 0]}>
                      {bySentiment.map((entry) => (
                        <Cell
                          key={entry.bucket}
                          fill={
                            entry.bucket === "Positive"
                              ? "#10b981"
                              : entry.bucket === "Negative"
                              ? "#f59e0b"
                              : entry.bucket === "Empty Bio"
                              ? "#64748b"
                              : "#38bdf8"
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>
          )}

          {view === "scatter" && (
            <>
              <div className="mb-4">
                <h3 className="text-sm font-semibold text-white">
                  Bio Sentiment Polarity vs. Kisses per Visit (Sampled Users)
                </h3>
                <p className="text-xs text-slate-400">
                  Real behavioral conversion spans both positive and negative/empty bios
                </p>
              </div>
              <div className="h-[320px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      dataKey="sentiment"
                      name="Sentiment"
                      domain={[-1, 1]}
                      stroke="#94a3b8"
                      fontSize={12}
                    />
                    <YAxis
                      type="number"
                      dataKey="kisses_per_visit"
                      name="Kisses/Visit"
                      stroke="#94a3b8"
                      fontSize={12}
                    />
                    <ZAxis type="number" dataKey="recency_score" range={[28, 120]} name="Recency" />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3", stroke: "#475569" }}
                      contentStyle={{
                        backgroundColor: "#0c1320",
                        borderColor: "#334155",
                        borderRadius: "0.75rem",
                        fontSize: "12px",
                      }}
                      formatter={(val, name) => [Number(val).toFixed(3), name]}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Scatter name="Standard Tier (0)" data={negScatter} fill="#38bdf8" fillOpacity={0.55} />
                    <Scatter name="High-Intent Tier (1)" data={posScatter} fill="#10b981" fillOpacity={0.8} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </div>

        <div className="lab-card flex flex-col justify-between p-5">
          <div className="space-y-4">
            <h3 className="text-sm font-semibold text-white">Cohort Breakdown</h3>
            <div className="space-y-2.5">
              {byIntent.map((row) => (
                <div key={row.intent} className="lab-subcard flex items-center justify-between px-3.5 py-2.5">
                  <div className="flex items-center gap-2.5">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: INTENT_COLORS[row.intent] || "#94a3b8" }}
                    />
                    <div>
                      <p className="text-xs font-semibold uppercase tracking-wide text-slate-200">
                        {row.intent}
                      </p>
                      <p className="font-mono text-[11px] text-slate-500">
                        n={row.count.toLocaleString()} · avg {Number(row.avg_kisses_per_visit).toFixed(3)} k/v
                      </p>
                    </div>
                  </div>
                  <div className="text-right">
                    <p className="font-mono text-xs font-semibold text-revealed">
                      {fmtPct(row.high_intent_rate)}
                    </p>
                    <p className="text-[11px] text-slate-500">high-intent</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
          <p className="mt-4 border-t border-slate-800/80 pt-3 text-[11px] leading-relaxed text-slate-500">
            Positive class rate on the full dataset:{" "}
            <span className="font-mono text-slate-300">{fmtPct(metadata?.positive_rate)}</span>.
            Target definition: {metadata?.target_definition}
          </p>
        </div>
      </div>
    </section>
  );
}
