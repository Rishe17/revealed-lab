import { useMemo, useState } from "react";
import { ArrowDownRight, ArrowUpRight, CheckCircle2, Minus, Radio, Sparkles } from "lucide-react";

export default function RagLabSection({ scenariosPayload, ragSummary }) {
  const scenarios = scenariosPayload?.scenarios || [];
  const [selectedId, setSelectedId] = useState(scenarios[0]?.id || "");
  const [behaviorWeight, setBehaviorWeight] = useState(0.65);

  const activeScenario = useMemo(
    () => scenarios.find((s) => s.id === selectedId) || scenarios[0] || null,
    [scenarios, selectedId]
  );

  const rankedTop5 = useMemo(() => {
    if (!activeScenario) return [];
    const scored = activeScenario.candidates.map((c) => {
      const blended = (1 - behaviorWeight) * c.nlp_score_norm + behaviorWeight * c.behavior_score;
      return { ...c, blended };
    });
    scored.sort((a, b) => b.blended - a.blended);
    return scored.slice(0, 5).map((c, idx) => ({
      ...c,
      liveRank: idx + 1,
      liveDelta: c.stage1_rank - (idx + 1),
    }));
  }, [activeScenario, behaviorWeight]);

  if (!activeScenario) return null;

  const p = activeScenario.profile;

  return (
    <section id="rag-lab" className="scroll-mt-24 space-y-6">
      <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
        <div className="space-y-1.5">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-signal">
            03 · Live FAISS RAG + Behavioral Re-Ranker Lab
          </p>
          <h2 className="text-2xl font-semibold tracking-tight text-white md:text-3xl">
            Re-rank Top-5 matches live by revealed behavior weight
          </h2>
          <p className="max-w-2xl text-sm text-slate-400">
            Stage 1 retrieves Top-10 candidates from{" "}
            <span className="font-mono text-slate-300">faiss.IndexFlatIP</span> using pure Hugging
            Face bio cosine similarity. Drag the slider to blend in PyTorch Behavioral-Fusion
            scores and watch ranks and grounded explanations update instantly.
          </p>
        </div>

        {ragSummary && (
          <div className="flex flex-wrap gap-2 text-xs">
            <div className="lab-subcard px-3 py-2">
              <span className="text-slate-500">NDCG@5 Lift </span>
              <span className="font-mono font-semibold text-revealed">
                {Number(ragSummary.ndcg_at_5_nlp).toFixed(2)} →{" "}
                {Number(ragSummary.ndcg_at_5_fusion).toFixed(2)}
              </span>
            </div>
            <div className="lab-subcard px-3 py-2">
              <span className="text-slate-500">Top-1 Target Rate </span>
              <span className="font-mono font-semibold text-white">
                {Math.round(Number(ragSummary.nlp_top1_target_rate) * 100)}% →{" "}
                {Math.round(Number(ragSummary.fusion_top1_target_rate) * 100)}%
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Controls bar */}
      <div className="lab-card grid gap-6 p-5 lg:grid-cols-12 lg:items-center">
        <div className="space-y-2 lg:col-span-5">
          <label
            htmlFor="scenario-select"
            className="block font-mono text-[11px] uppercase tracking-wider text-slate-400"
          >
            Select Anonymized Query User ({scenarios.length} Scenarios)
          </label>
          <select
            id="scenario-select"
            value={activeScenario.id}
            onChange={(e) => setSelectedId(e.target.value)}
            className="w-full rounded-xl border border-slate-700 bg-ink-950 px-3.5 py-2.5 text-sm text-slate-100 focus:border-revealed focus:outline-none"
          >
            {scenarios.map((sc) => (
              <option key={sc.id} value={sc.id}>
                {sc.id.toUpperCase()} · {sc.user_id} — {sc.archetype} ({sc.profile.age}y)
              </option>
            ))}
          </select>
        </div>

        <div className="space-y-2.5 lg:col-span-7">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-stated">0% Pure NLP (Bio Cosine)</span>
            <span className="rounded-full bg-slate-800 px-3 py-1 font-mono font-semibold text-white">
              Revealed Behavior Weight: {Math.round(behaviorWeight * 100)}%
            </span>
            <span className="font-medium text-revealed">100% Behavioral DL + RAG</span>
          </div>
          <input
            aria-label="Revealed Behavior Weight"
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={behaviorWeight}
            onChange={(e) => setBehaviorWeight(parseFloat(e.target.value))}
            className="revealed-slider w-full"
          />
          <div className="flex justify-between text-[11px] text-slate-500">
            <span>Stage 1 FAISS retrieval order</span>
            <span>Balanced hybrid re-rank</span>
            <span>Full PyTorch behavioral priority</span>
          </div>
        </div>
      </div>

      {/* Main split */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Query profile */}
        <div className="lab-card space-y-4 p-5 lg:col-span-4">
          <div className="flex items-start justify-between">
            <div>
              <span className="font-mono text-[11px] text-slate-500">
                QUERY · {activeScenario.user_id}
              </span>
              <h3 className="text-lg font-semibold text-white">
                {p.age}y · {p.city_region}
              </h3>
            </div>
            <span className="rounded-full bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-300">
              {activeScenario.archetype}
            </span>
          </div>

          <div className="lab-subcard p-3.5">
            <p className="mb-1 font-mono text-[10px] uppercase tracking-wider text-slate-500">
              Stated Bio
            </p>
            <p className="text-sm leading-relaxed text-slate-200">{p.bio}</p>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {(p.stated_intents.length ? p.stated_intents : ["unspecified"]).map((intent) => (
              <span
                key={intent}
                className="rounded-full border border-stated/40 bg-stated/10 px-2.5 py-0.5 font-mono text-[11px] uppercase text-stated"
              >
                {intent}
              </span>
            ))}
            {p.is_online && (
              <span className="inline-flex items-center gap-1 rounded-full border border-revealed/40 bg-revealed/10 px-2.5 py-0.5 font-mono text-[11px] text-revealed">
                <Radio className="h-3 w-3" /> online
              </span>
            )}
            {p.is_verified && (
              <span className="inline-flex items-center gap-1 rounded-full border border-indigo-400/40 bg-indigo-500/10 px-2.5 py-0.5 font-mono text-[11px] text-indigo-300">
                <CheckCircle2 className="h-3 w-3" /> verified
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="lab-subcard p-2.5">
              <p className="text-[11px] text-slate-500">Bio Sentiment</p>
              <p className="font-mono text-sm font-semibold text-white">
                {Number(p.sentiment).toFixed(2)}
              </p>
            </div>
            <div className="lab-subcard p-2.5">
              <p className="text-[11px] text-slate-500">Kisses / Visit</p>
              <p className="font-mono text-sm font-semibold text-revealed">
                {Number(p.kisses_per_visit).toFixed(3)}
              </p>
            </div>
            <div className="lab-subcard p-2.5">
              <p className="text-[11px] text-slate-500">Recency Score</p>
              <p className="font-mono text-sm font-semibold text-white">
                {Number(p.recency_score).toFixed(2)}
              </p>
            </div>
            <div className="lab-subcard p-2.5">
              <p className="text-[11px] text-slate-500">Fans</p>
              <p className="font-mono text-sm font-semibold text-white">{p.fans}</p>
            </div>
          </div>

          <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-3 text-xs leading-relaxed text-amber-200/90">
            <span className="mb-1 flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wide text-amber-300">
              <Sparkles className="h-3.5 w-3.5" /> Scenario Shift Insight
            </span>
            {activeScenario.summary_insight}
          </div>
        </div>

        {/* Live Top-5 ranked candidates */}
        <div className="space-y-3 lg:col-span-8">
          {rankedTop5.map((cand) => {
            const delta = cand.liveDelta;
            const promoted = delta > 0;
            const demoted = delta < 0;
            return (
              <div
                key={cand.candidate_id}
                className="lab-card flex flex-col gap-3 p-4 transition hover:border-slate-700"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-slate-700 bg-ink-950 font-mono text-base font-bold text-white">
                      #{cand.liveRank}
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-sm font-semibold text-white">
                          {cand.candidate_id}
                        </span>
                        <span className="text-xs text-slate-400">{cand.age}y</span>
                        <span
                          className={`inline-flex items-center gap-0.5 rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold ${
                            promoted
                              ? "bg-emerald-500/15 text-emerald-300"
                              : demoted
                              ? "bg-rose-500/15 text-rose-300"
                              : "bg-slate-800 text-slate-400"
                          }`}
                        >
                          {promoted ? (
                            <ArrowUpRight className="h-3 w-3" />
                          ) : demoted ? (
                            <ArrowDownRight className="h-3 w-3" />
                          ) : (
                            <Minus className="h-3 w-3" />
                          )}
                          {promoted ? `+${delta}` : delta} vs S1 (#{cand.stage1_rank})
                        </span>
                      </div>
                      <p className="mt-0.5 line-clamp-2 text-xs text-slate-400">{cand.bio}</p>
                    </div>
                  </div>

                  <div className="flex items-center gap-4 text-right font-mono text-xs">
                    <div>
                      <p className="text-[10px] uppercase text-slate-500">NLP Sim</p>
                      <p className="font-semibold text-stated">{cand.nlp_similarity.toFixed(2)}</p>
                    </div>
                    <div>
                      <p className="text-[10px] uppercase text-slate-500">Behav DL</p>
                      <p className="font-semibold text-revealed">{cand.behavior_score.toFixed(2)}</p>
                    </div>
                    <div>
                      <p className="text-[10px] uppercase text-slate-500">Blended</p>
                      <p className="font-bold text-white">{cand.blended.toFixed(2)}</p>
                    </div>
                  </div>
                </div>

                {/* Blended progress bar */}
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-stated to-revealed transition-all duration-300"
                    style={{ width: `${Math.max(4, Math.min(100, cand.blended * 100))}%` }}
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                  <p className="leading-relaxed text-slate-300">{cand.rag_explanation}</p>
                  <span
                    className={`shrink-0 rounded-md px-2 py-0.5 font-mono text-[10px] ${
                      cand.signals.target === 1
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    target={cand.signals.target}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
