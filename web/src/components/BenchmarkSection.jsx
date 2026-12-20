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
  behavioral: "#10b981",
  text: "#38bdf8",
  static: "#f59e0b",
};

function fmtSigned(v, invertGood = false) {
  const n = Number(v || 0);
  const sign = n > 0 ? "+" : "";
  const good = invertGood ? n < 0 : n > 0;
  return { text: `${sign}${n.toFixed(4)}`, good };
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
      ideal: pt.mean_pred,
    };
  });

  const topAttrs = (attribution || []).slice(0, 12).map((a) => ({
    ...a,
    shortName: a.feature
      .replace("HF Bio Embedding (384-d)", "HF Bio Emb (384d)")
      .replace("HF Bio Embedding (384-d sum)", "HF Bio Emb (384d)"),
  }));

  const kpis = [
    {
      label: "ROC-AUC (Test)",
      staticVal: staticM?.test?.roc_auc,
      fusionVal: fusionM?.test?.roc_auc,
      delta: fmtSigned(lift?.roc_auc_delta),
    },
    {
      label: "PR-AUC (Test)",
      staticVal: staticM?.test?.pr_auc,
      fusionVal: fusionM?.test?.pr_auc,
      delta: fmtSigned(lift?.pr_auc_delta),
    },
    {
      label: "F1 Score (Test)",
      staticVal: staticM?.test?.f1,
      fusionVal: fusionM?.test?.f1,
      delta: fmtSigned(lift?.f1_delta),
    },
    {
      label: "Brier Loss (↓ better)",
      staticVal: staticM?.test?.brier,
      fusionVal: fusionM?.test?.brier,
      delta: fmtSigned(lift?.brier_delta, true),
    },
  ];

  return (
    <section id="benchmark" className="scroll-mt-24 space-y-6">
      <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
        <div className="space-y-1.5">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-revealed">
            02 · PyTorch Deep Learning Benchmark
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-white md:text-3xl">
            Static NLP MLP vs. Behavioral-Fusion Dual-Branch Net
          </h2>
          <p className="max-w-2xl text-sm text-slate-400">
            Both models train on the exact same stratified 80/20 split (seed 42) with AdamW and
            train-only scalers. Model B fuses Hugging Face representations with real behavioral
            telemetry via Multi-Head Cross-Attention and sigmoid residual gating.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-800 bg-ink-900 p-1 text-xs font-medium">
          {[
            { id: "auc", label: "Val ROC-AUC" },
            { id: "loss", label: "Val Loss" },
            { id: "cal", label: "Calibration" },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setChartTab(tab.id)}
              className={`rounded-lg px-3 py-1.5 transition ${
                chartTab === tab.id
                  ? "bg-slate-800 text-white shadow-sm"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* KPI lift cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {kpis.map((kpi) => (
          <div key={kpi.label} className="lab-card p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-400">{kpi.label}</span>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ${
                  kpi.delta.good
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-amber-500/15 text-amber-300"
                }`}
              >
                {kpi.delta.text}
              </span>
            </div>
            <div className="flex items-baseline gap-2.5">
              <span className="font-mono text-2xl font-bold text-white">
                {Number(kpi.fusionVal || 0).toFixed(4)}
              </span>
              <span className="font-mono text-xs text-slate-500">
                vs {Number(kpi.staticVal || 0).toFixed(4)}
              </span>
            </div>
            <div className="flex items-center gap-3 text-[11px] text-slate-400">
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-revealed" /> Fusion
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-stated" /> Static NLP
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* Charts grid */}
      <div className="grid gap-5 lg:grid-cols-5">
        <div className="lab-card p-5 lg:col-span-3">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white">
                {chartTab === "auc"
                  ? "Validation ROC-AUC Across Epochs"
                  : chartTab === "loss"
                  ? "Validation BCE Loss Across Epochs"
                  : "Test Reliability / Calibration Bins"}
              </h3>
              <p className="text-xs text-slate-400">
                {chartTab === "cal"
                  ? "Observed positive fraction per predicted probability bin"
                  : "Epoch-by-epoch telemetry from real PyTorch training runs"}
              </p>
            </div>
          </div>

          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              {chartTab === "cal" ? (
                <BarChart data={calibrationData} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="bin" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 1]} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0c1320",
                      borderColor: "#334155",
                      borderRadius: "0.75rem",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar dataKey="static_pos" name="Static NLP Observed" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="fusion_pos" name="Fusion Observed" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              ) : (
                <LineChart data={combinedHistory} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                  <YAxis
                    stroke="#94a3b8"
                    fontSize={12}
                    domain={chartTab === "auc" ? [0.4, 1.0] : ["auto", "auto"]}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0c1320",
                      borderColor: "#334155",
                      borderRadius: "0.75rem",
                      fontSize: "12px",
                    }}
                    formatter={(val) => Number(val).toFixed(4)}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Line
                    type="monotone"
                    dataKey={chartTab === "auc" ? "static_auc" : "static_loss"}
                    name="Model A — Static NLP MLP"
                    stroke="#38bdf8"
                    strokeWidth={2.5}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey={chartTab === "auc" ? "fusion_auc" : "fusion_loss"}
                    name="Model B — Behavioral Fusion"
                    stroke="#10b981"
                    strokeWidth={2.5}
                    dot={false}
                  />
                </LineChart>
              )}
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lab-card p-5 lg:col-span-2">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-white">Gradient × Input Attribution</h3>
            <p className="text-xs text-slate-400">
              Normalized mean |x · ∂logit/∂x| on the held-out test split
            </p>
          </div>
          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topAttrs}
                layout="vertical"
                margin={{ top: 4, right: 14, left: 6, bottom: 4 }}
              >
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  stroke="#94a3b8"
                  fontSize={11}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                />
                <YAxis
                  type="category"
                  dataKey="shortName"
                  width={126}
                  stroke="#cbd5e1"
                  fontSize={10.5}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0c1320",
                    borderColor: "#334155",
                    borderRadius: "0.75rem",
                    fontSize: "12px",
                  }}
                  formatter={(v) => `${(Number(v) * 100).toFixed(2)}%`}
                />
                <Bar dataKey="importance" name="Attribution" radius={[0, 4, 4, 0]}>
                  {topAttrs.map((entry) => (
                    <Cell
                      key={entry.feature}
                      fill={BRANCH_COLORS[entry.branch] || "#94a3b8"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {ablationM && (
        <div className="lab-subcard flex flex-col gap-2 px-4 py-3 text-xs text-slate-300 md:flex-row md:items-center md:justify-between">
          <div>
            <span className="font-mono font-semibold text-signal">Anti-Leakage Ablation:</span>{" "}
            <span>
              {ablationM.name} (excludes target-adjacent ratio features) achieves ROC-AUC{" "}
              <span className="font-mono font-semibold text-white">
                {Number(ablationM.test?.roc_auc || 0).toFixed(4)}
              </span>
              , PR-AUC{" "}
              <span className="font-mono font-semibold text-white">
                {Number(ablationM.test?.pr_auc || 0).toFixed(4)}
              </span>
              , F1{" "}
              <span className="font-mono font-semibold text-white">
                {Number(ablationM.test?.f1 || 0).toFixed(4)}
              </span>
              .
            </span>
          </div>
          <span className="font-mono text-[11px] text-slate-500">
            Static NLP baseline: {Number(staticM?.test?.roc_auc || 0).toFixed(4)}
          </span>
        </div>
      )}
    </section>
  );
}
