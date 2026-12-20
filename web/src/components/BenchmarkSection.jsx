import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const BRANCH_COLORS = {
  behavioral: "#7bc3a5",
  text: "#88bddc",
  static: "#eba687",
};

const FRIENDLY_NAMES = {
  kisses_per_visit_log: "Past likes per visit",
  isOnline: "Online right now",
  isMobile: "Uses mobile app",
  recency_score: "Recently active",
  flirtInterests_date: 'Ticked "date"',
  flirtInterests_chat: 'Ticked "chat"',
  flirtInterests_friends: 'Ticked "friends"',
  isVerified: "Verified profile",
  isNew: "New account",
  isHighlighted: "Featured profile",
  isVip: "VIP account",
  isFlirtstar: "Flirtstar badge",
  connectedToFacebook: "Linked Facebook",
  counts_fans_log: "Follower count",
  counts_details: "Profile details filled",
  counts_pictures: "Number of photos",
  lang_count: "Languages listed",
  engagement_velocity_log: "Recent like speed",
  "HF Bio Embedding (384-d)": "Bio wording (AI)",
  "HF Bio Embedding (384-d sum)": "Bio wording (AI)",
  sentiment_score: "Bio mood",
  sentiment_confidence: "Bio expressiveness",
  bio_word_len: "Bio length",
  bio_char_len: "Bio characters",
  has_bio: "Has a bio",
  intent_clarity: "How clear goal is",
  age: "Age",
};

const TOOLTIP_STYLE = {
  backgroundColor: "#ffffff",
  borderColor: "#e8dfd2",
  borderRadius: "14px",
  fontSize: "12px",
  color: "#262320",
  boxShadow: "0 8px 24px -10px rgba(38, 35, 32, 0.14)",
};

function fmtSigned(v, invertGood = false) {
  const n = Number(v || 0);
  const sign = n > 0 ? "+" : "";
  const good = invertGood ? n < 0 : n > 0;
  return { text: `${sign}${n.toFixed(3)}`, good };
}

export default function BenchmarkSection({ models, lift, attribution }) {
  const [chartTab, setChartTab] = useState("auc");

  const staticM = models?.static_nlp;
  const fusionM = models?.behavioral_fusion;
  const ablationM = models?.ablation_no_ratio;

  const combinedHistory = (staticM?.history || []).map((pt, idx) => {
    const fpt = fusionM?.history?.[idx] || {};
    return {
      epoch: pt.epoch,
      static_auc: pt.val_roc_auc,
      fusion_auc: fpt.val_roc_auc,
      static_loss: pt.val_loss,
      fusion_loss: fpt.val_loss,
    };
  });

  const calibrationData = (staticM?.calibration || []).map((pt, idx) => {
    const fpt = fusionM?.calibration?.[idx] || {};
    return {
      bin: pt.bin,
      static_pos: pt.frac_pos,
      fusion_pos: fpt.frac_pos,
    };
  });

  const topAttrs = (attribution || []).slice(0, 10).map((a) => ({
    ...a,
    friendly: FRIENDLY_NAMES[a.feature] || a.feature,
  }));

  const kpis = [
    {
      label: "Overall accuracy score",
      hint: "ROC-AUC (higher = better)",
      staticVal: staticM?.test?.roc_auc,
      fusionVal: fusionM?.test?.roc_auc,
      delta: fmtSigned(lift?.roc_auc_delta),
    },
    {
      label: "Spotting real interest",
      hint: "PR-AUC (higher = better)",
      staticVal: staticM?.test?.pr_auc,
      fusionVal: fusionM?.test?.pr_auc,
      delta: fmtSigned(lift?.pr_auc_delta),
    },
    {
      label: "Hits vs. misses balance",
      hint: "F1 score (higher = better)",
      staticVal: staticM?.test?.f1,
      fusionVal: fusionM?.test?.f1,
      delta: fmtSigned(lift?.f1_delta),
    },
    {
      label: "Average guess error",
      hint: "Brier score (lower = better)",
      staticVal: staticM?.test?.brier,
      fusionVal: fusionM?.test?.brier,
      delta: fmtSigned(lift?.brier_delta, true),
    },
  ];

  return (
    <section id="benchmark" className="scroll-mt-24 space-y-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div className="space-y-1.5">
          <span className="inline-block rounded-full bg-mintsoft px-3 py-0.5 text-xs font-semibold text-mintdeep">
            Part 2 · Which model wins
          </span>
          <h2 className="font-serif text-3xl font-semibold tracking-tight text-ink">
            Reading bios alone is basically a coin flip
          </h2>
          <p className="max-w-2xl text-sm leading-relaxed text-muted">
            We trained two neural networks on the exact same 80/20 split of users.{" "}
            <strong className="font-semibold text-skydeep">Model A</strong> only reads the bio and
            basic profile fields. <strong className="font-semibold text-mintdeep">Model B</strong>{" "}
            adds real app habits.
          </p>
        </div>

        <div className="inline-flex rounded-full border border-line bg-sand/80 p-1 text-xs font-semibold">
          {[
            { id: "auc", label: "Score" },
            { id: "loss", label: "Mistakes" },
            { id: "cal", label: "Honesty" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setChartTab(tab.id)}
              className={`rounded-full px-3.5 py-1.5 transition ${
                chartTab === tab.id
                  ? "bg-white text-ink shadow-sm"
                  : "text-muted hover:text-ink"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* KPI cards */}
      <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map((kpi) => (
          <div key={kpi.label} className="paper-card space-y-2.5 p-5">
            <div className="flex items-start justify-between gap-2">
              <div>
                <p className="text-xs font-semibold text-ink">{kpi.label}</p>
                <p className="text-[11px] text-muted">{kpi.hint}</p>
              </div>
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-bold ${
                  kpi.delta.good
                    ? "bg-mintsoft text-mintdeep"
                    : "bg-peachsoft text-peachdeep"
                }`}
              >
                {kpi.delta.text}
              </span>
            </div>
            <div className="flex items-baseline gap-2">
              <span className="font-serif text-3xl font-semibold text-ink">
                {Number(kpi.fusionVal || 0).toFixed(3)}
              </span>
              <span className="text-xs text-muted">
                vs {Number(kpi.staticVal || 0).toFixed(3)}
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Charts */}
      <div className="grid gap-5 lg:grid-cols-5">
        <div className="paper-card p-6 lg:col-span-3">
          <div className="mb-4">
            <h3 className="text-base font-semibold text-ink">
              {chartTab === "auc"
                ? "How fast each model got smarter"
                : chartTab === "loss"
                ? "How quickly mistakes dropped"
                : "When a model says 80%, is it right 80% of the time?"}
            </h3>
            <p className="text-xs text-muted">
              {chartTab === "cal"
                ? "Actual share of high-interest users inside each predicted bucket"
                : `Measured across ${combinedHistory.length} real training rounds on unseen test users`}
            </p>
          </div>

          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              {chartTab === "cal" ? (
                <BarChart data={calibrationData} margin={{ top: 10, right: 12, left: -6, bottom: 8 }}>
                  <CartesianGrid stroke="#ede6db" strokeDasharray="4 4" vertical={false} />
                  <XAxis dataKey="bin" stroke="#7a7167" fontSize={11.5} />
                  <YAxis stroke="#7a7167" fontSize={11.5} domain={[0, 1]} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                  <Bar dataKey="static_pos" name="Bios only" fill="#88bddc" radius={[8, 8, 0, 0]} />
                  <Bar dataKey="fusion_pos" name="Bios + habits" fill="#7bc3a5" radius={[8, 8, 0, 0]} />
                </BarChart>
              ) : (
                <LineChart data={combinedHistory} margin={{ top: 10, right: 12, left: -6, bottom: 8 }}>
                  <CartesianGrid stroke="#ede6db" strokeDasharray="4 4" vertical={false} />
                  <XAxis dataKey="epoch" stroke="#7a7167" fontSize={11.5} />
                  <YAxis
                    stroke="#7a7167"
                    fontSize={11.5}
                    domain={chartTab === "auc" ? [0.4, 1.0] : ["auto", "auto"]}
                  />
                  <Tooltip
                    contentStyle={TOOLTIP_STYLE}
                    formatter={(val) => Number(val).toFixed(4)}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                  <Line
                    type="monotone"
                    dataKey={chartTab === "auc" ? "static_auc" : "static_loss"}
                    name="Model A: Bios only"
                    stroke="#69a9cf"
                    strokeWidth={3}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey={chartTab === "auc" ? "fusion_auc" : "fusion_loss"}
                    name="Model B: Bios + habits"
                    stroke="#58ad8b"
                    strokeWidth={3}
                    dot={false}
                  />
                </LineChart>
              )}
            </ResponsiveContainer>
          </div>
        </div>

        <div className="paper-card p-6 lg:col-span-2">
          <div className="mb-3">
            <h3 className="text-base font-semibold text-ink">What mattered most</h3>
            <p className="text-xs text-muted">
              Green = habits · Blue = bio text · Peach = static profile info
            </p>
          </div>
          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topAttrs}
                layout="vertical"
                margin={{ top: 4, right: 14, left: 6, bottom: 4 }}
              >
                <CartesianGrid stroke="#ede6db" strokeDasharray="4 4" horizontal={false} />
                <XAxis
                  type="number"
                  stroke="#7a7167"
                  fontSize={11}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                />
                <YAxis
                  type="category"
                  dataKey="friendly"
                  width={122}
                  stroke="#4d463f"
                  fontSize={11}
                />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  formatter={(v) => [`${(Number(v) * 100).toFixed(1)}%`, "Influence"]}
                />
                <Bar dataKey="importance" name="Influence" radius={[0, 8, 8, 0]}>
                  {topAttrs.map((entry) => (
                    <Cell
                      key={entry.feature}
                      fill={BRANCH_COLORS[entry.branch] || "#b9b0a5"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {ablationM && (
        <div className="rounded-2xl border border-butter/90 bg-buttersoft px-5 py-4 text-xs leading-relaxed text-butterdeep md:text-sm">
          <strong className="font-semibold text-ink">Fairness check (no cheating):</strong>{" "}
          Model B&apos;s huge <span className="font-semibold">{Number(fusionM?.test?.roc_auc).toFixed(3)}</span> score
          uses past likes-per-visit, which is naturally close to the target we&apos;re predicting.
          When we <em className="not-italic font-semibold">remove</em> all likes/visit numbers and only
          keep simple habits like being online, verified, and recently active, it{" "}
          <strong>still beats reading bios alone</strong> (
          <span className="font-semibold">{Number(ablationM.test?.roc_auc).toFixed(3)}</span> vs.{" "}
          <span className="font-semibold">{Number(staticM?.test?.roc_auc).toFixed(3)}</span>).
        </div>
      )}
    </section>
  );
}
