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

const INTENT_LABELS = {
  date: "Looking to date",
  friends: "Just friends",
  chat: "Just chatting",
  multi: "Picked several",
  none: "Picked nothing",
};

const INTENT_COLORS = {
  date: "#66b394",
  friends: "#69a9cf",
  chat: "#e59672",
  multi: "#9e8ed1",
  none: "#b9b0a5",
};

const TOOLTIP_STYLE = {
  backgroundColor: "#ffffff",
  borderColor: "#e8dfd2",
  borderRadius: "14px",
  fontSize: "12px",
  color: "#262320",
  boxShadow: "0 8px 24px -10px rgba(38, 35, 32, 0.14)",
};

function fmtPct(v) {
  return `${(Number(v || 0) * 100).toFixed(1)}%`;
}

export default function TelemetrySection({ telemetry, metadata }) {
  const [view, setView] = useState("intent");
  const byIntent = (telemetry?.by_stated_intent || []).map((row) => ({
    ...row,
    label: INTENT_LABELS[row.intent] || row.intent,
  }));
  const bySentiment = telemetry?.sentiment_buckets || [];
  const scatter = telemetry?.scatter_sample || [];

  const posScatter = scatter.filter((d) => d.target === 1);
  const negScatter = scatter.filter((d) => d.target === 0);
  const noneRow = byIntent.find((r) => r.intent === "none");
  const chatRow = byIntent.find((r) => r.intent === "chat");

  return (
    <section id="telemetry" className="scroll-mt-24 space-y-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div className="space-y-1.5">
          <span className="inline-block rounded-full bg-skysoft px-3 py-0.5 text-xs font-semibold text-skydeep">
            Part 1 · What we found
          </span>
          <h2 className="font-serif text-3xl font-semibold tracking-tight text-ink">
            Profile labels don&apos;t tell the whole story
          </h2>
          <p className="max-w-2xl text-sm leading-relaxed text-muted">
            We compared what people <em className="not-italic font-medium text-ink">said</em> they
            wanted (and how upbeat their bio sounded) against what actually happened in the app:
            how often visits turned into likes.
          </p>
        </div>

        <div className="inline-flex rounded-full border border-line bg-sand/80 p-1 text-xs font-semibold">
          {[
            { id: "intent", label: "By goal" },
            { id: "sentiment", label: "By bio mood" },
            { id: "scatter", label: "All users" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setView(tab.id)}
              className={`rounded-full px-3.5 py-1.5 transition ${
                view === tab.id
                  ? "bg-white text-ink shadow-sm"
                  : "text-muted hover:text-ink"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <div className="paper-card p-6 lg:col-span-2">
          {view === "intent" && (
            <>
              <div className="mb-4">
                <h3 className="text-base font-semibold text-ink">
                  Who actually gets strong interest vs. who is online
                </h3>
                <p className="text-xs text-muted">
                  Grouped by the &ldquo;looking for&rdquo; checkbox people ticked on their profile
                </p>
              </div>
              <div className="h-[310px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={byIntent} margin={{ top: 10, right: 12, left: -6, bottom: 8 }}>
                    <CartesianGrid stroke="#ede6db" strokeDasharray="4 4" vertical={false} />
                    <XAxis dataKey="label" stroke="#7a7167" fontSize={11.5} />
                    <YAxis
                      stroke="#7a7167"
                      fontSize={11.5}
                      tickFormatter={(v) => `${Math.round(v * 100)}%`}
                    />
                    <Tooltip
                      contentStyle={TOOLTIP_STYLE}
                      formatter={(val, name) => [fmtPct(val), name]}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                    <Bar
                      dataKey="high_intent_rate"
                      name="High-interest group"
                      fill="#7bc3a5"
                      radius={[8, 8, 0, 0]}
                    />
                    <Bar
                      dataKey="online_rate"
                      name="Currently online"
                      fill="#88bddc"
                      radius={[8, 8, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>
          )}

          {view === "sentiment" && (
            <>
              <div className="mb-4">
                <h3 className="text-base font-semibold text-ink">
                  Does a happier bio get more interest? Barely.
                </h3>
                <p className="text-xs text-muted">
                  Even people with no bio at all perform almost the same as people with negative bios
                </p>
              </div>
              <div className="h-[310px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={bySentiment} margin={{ top: 10, right: 12, left: -6, bottom: 8 }}>
                    <CartesianGrid stroke="#ede6db" strokeDasharray="4 4" vertical={false} />
                    <XAxis dataKey="bucket" stroke="#7a7167" fontSize={12} />
                    <YAxis
                      stroke="#7a7167"
                      fontSize={11.5}
                      tickFormatter={(v) => `${Math.round(v * 100)}%`}
                    />
                    <Tooltip
                      contentStyle={TOOLTIP_STYLE}
                      formatter={(val) => [fmtPct(val), "High-interest group"]}
                    />
                    <Bar dataKey="high_intent_rate" name="High-interest group" radius={[8, 8, 0, 0]}>
                      {bySentiment.map((entry) => (
                        <Cell
                          key={entry.bucket}
                          fill={
                            entry.bucket === "Positive"
                              ? "#7bc3a5"
                              : entry.bucket === "Negative"
                              ? "#eba687"
                              : entry.bucket === "Empty Bio"
                              ? "#c7bfb3"
                              : "#88bddc"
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
                <h3 className="text-base font-semibold text-ink">
                  Bio mood vs. likes per profile visit
                </h3>
                <p className="text-xs text-muted">
                  Each dot is one real user (bigger dot = more recently active). Notice there&apos;s no clean line.
                </p>
              </div>
              <div className="h-[310px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 12, left: -6, bottom: 8 }}>
                    <CartesianGrid stroke="#ede6db" strokeDasharray="4 4" />
                    <XAxis
                      type="number"
                      dataKey="sentiment"
                      name="Bio mood"
                      domain={[-1, 1]}
                      stroke="#7a7167"
                      fontSize={11.5}
                    />
                    <YAxis
                      type="number"
                      dataKey="kisses_per_visit"
                      name="Likes / visit"
                      stroke="#7a7167"
                      fontSize={11.5}
                    />
                    <ZAxis type="number" dataKey="recency_score" range={[28, 120]} name="Recency" />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3", stroke: "#c9bfb0" }}
                      contentStyle={TOOLTIP_STYLE}
                      formatter={(val, name) => [Number(val).toFixed(3), name]}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                    <Scatter name="Typical user" data={negScatter} fill="#88bddc" fillOpacity={0.6} />
                    <Scatter name="High-interest user" data={posScatter} fill="#66b394" fillOpacity={0.85} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </div>

        <div className="paper-card flex flex-col justify-between p-6">
          <div className="space-y-3.5">
            <h3 className="text-base font-semibold text-ink">Quick breakdown</h3>
            <div className="space-y-2.5">
              {byIntent.map((row) => (
                <div key={row.intent} className="soft-tile flex items-center justify-between px-3.5 py-2.5">
                  <div className="flex items-center gap-2.5">
                    <span
                      className="h-3 w-3 rounded-full"
                      style={{ backgroundColor: INTENT_COLORS[row.intent] || "#b9b0a5" }}
                    />
                    <div>
                      <p className="text-xs font-semibold text-ink">{row.label}</p>
                      <p className="text-[11px] text-muted">
                        {row.count.toLocaleString()} people · {(Number(row.avg_kisses_per_visit) * 100).toFixed(1)} likes per 100 visits
                      </p>
                    </div>
                  </div>
                  <div className="text-right">
                    <p className="text-xs font-bold text-mintdeep">{fmtPct(row.high_intent_rate)}</p>
                    <p className="text-[10px] text-muted">strong</p>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 rounded-2xl bg-buttersoft p-3.5 text-xs leading-relaxed text-butterdeep">
            {noneRow && chatRow ? (
              <>
                <strong>Fun surprise:</strong> people who left their goal blank actually averaged{" "}
                <strong>{(Number(noneRow.avg_kisses_per_visit) * 100).toFixed(1)} likes per 100 visits</strong>{" "}
                — higher than people who picked &ldquo;just chatting&rdquo; (
                {(Number(chatRow.avg_kisses_per_visit) * 100).toFixed(1)}).{" "}
              </>
            ) : null}
            Overall, <strong>{fmtPct(metadata?.positive_rate)}</strong> of users fall in the high-interest group.
          </div>
        </div>
      </div>
    </section>
  );
}
