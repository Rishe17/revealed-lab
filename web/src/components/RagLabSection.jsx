import { useMemo, useState } from "react";
import { ArrowDown, ArrowUp, BadgeCheck, Minus, Radio, Sparkles } from "lucide-react";

function explainSimply(cand, delta) {
  const sig = cand.signals;
  const bits = [];
  if (sig.is_online) bits.push("online now");
  if (sig.is_verified) bits.push("verified");
  if (sig.recency_score >= 0.7) bits.push("very active recently");
  else if (sig.recency_score <= 0.35) bits.push("barely active lately");
  if (sig.intent_overlap >= 0.99) bits.push("same goal");
  const likesPer100 = (sig.kisses_per_visit * 100).toFixed(1);
  const status = bits.length ? ` (${bits.join(", ")})` : "";

  if (delta >= 2) {
    return `Moved up ${delta} spots because of real activity: ${likesPer100} likes per 100 visits${status}.`;
  }
  if (delta <= -2) {
    return `Dropped ${Math.abs(delta)} spots — bio sounded similar, but weaker activity: ${likesPer100} likes per 100 visits${status}.`;
  }
  return `Stayed around the same spot with ${likesPer100} likes per 100 visits${status}.`;
}

function humanArchetype(raw) {
  if (raw.includes("High Bio")) return "Similar bio, very different activity";
  if (raw.includes("Empty Bio")) return "No bio, habits do the work";
  if (raw.includes("Date")) return "Looking to date";
  if (raw.includes("Friends")) return "Looking for friends";
  return "Mixed profile";
}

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
          <span className="inline-block rounded-full bg-peachsoft px-3 py-0.5 text-xs font-semibold text-peachdeep">
            Part 3 · Try the matchmaker
          </span>
          <h2 className="font-serif text-3xl font-semibold tracking-tight text-ink">
            Slide to see who moves up and who drops
          </h2>
          <p className="max-w-2xl text-sm leading-relaxed text-muted">
            First, we find 10 people with the most similar bios. Then drag the slider below to mix
            in real app behavior — and watch the top 5 reshuffle right in front of you.
          </p>
        </div>

        {ragSummary && (
          <div className="flex flex-wrap gap-2 text-xs">
            <div className="rounded-full border border-mintline/35 bg-mintsoft px-3.5 py-1.5 font-medium text-mintdeep">
              Top pick actually active:{" "}
              <strong>{Math.round(Number(ragSummary.nlp_top1_target_rate) * 100)}%</strong> →{" "}
              <strong>{Math.round(Number(ragSummary.fusion_top1_target_rate) * 100)}%</strong>
            </div>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="paper-card grid gap-6 p-6 lg:grid-cols-12 lg:items-center">
        <div className="space-y-2 lg:col-span-5">
          <label
            htmlFor="scenario-select"
            className="block text-xs font-semibold text-ink"
          >
            Pick a sample person ({scenarios.length} real anonymized cases)
          </label>
          <select
            id="scenario-select"
            value={activeScenario.id}
            onChange={(e) => setSelectedId(e.target.value)}
            className="w-full rounded-2xl border border-line bg-cream px-3.5 py-2.5 text-sm text-ink focus:border-mintline focus:outline-none"
          >
            {scenarios.map((sc, idx) => (
              <option key={sc.id} value={sc.id}>
                Person #{idx + 1} ({sc.profile.age}y) — {humanArchetype(sc.archetype)}
              </option>
            ))}
          </select>
        </div>

        <div className="space-y-2.5 lg:col-span-7">
          <div className="flex items-center justify-between text-xs font-semibold">
            <span className="text-skydeep">Only read bios</span>
            <span className="rounded-full bg-sand px-3 py-1 text-ink">
              Trust actions: {Math.round(behaviorWeight * 100)}%
            </span>
            <span className="text-mintdeep">Only trust actions</span>
          </div>
          <input
            aria-label="Trust actions weight"
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={behaviorWeight}
            onChange={(e) => setBehaviorWeight(parseFloat(e.target.value))}
            className="pastel-slider w-full"
          />
          <div className="flex justify-between text-[11px] text-muted">
            <span>0% (classic bio search)</span>
            <span>50/50 mix</span>
            <span>100% (real habits win)</span>
          </div>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Sample user card */}
        <div className="paper-card space-y-4 p-6 lg:col-span-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="text-xs font-medium text-muted">Looking for matches</p>
              <h3 className="font-serif text-2xl font-semibold text-ink">
                Age {p.age} · {activeScenario.user_id}
              </h3>
            </div>
            <span className="rounded-full bg-lavsoft px-2.5 py-1 text-[11px] font-semibold text-lavdeep">
              {p.city_region}
            </span>
          </div>

          <div className="soft-tile p-3.5">
            <p className="mb-1 text-[11px] font-semibold text-muted">What their bio says</p>
            <p className="text-sm leading-relaxed text-ink">{p.bio}</p>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {(p.stated_intents.length ? p.stated_intents : ["no goal picked"]).map((intent) => (
              <span
                key={intent}
                className="rounded-full bg-skysoft px-2.5 py-0.5 text-[11px] font-semibold capitalize text-skydeep"
              >
                {intent}
              </span>
            ))}
            {p.is_online && (
              <span className="inline-flex items-center gap-1 rounded-full bg-mintsoft px-2.5 py-0.5 text-[11px] font-semibold text-mintdeep">
                <Radio className="h-3 w-3" /> Online now
              </span>
            )}
            {p.is_verified && (
              <span className="inline-flex items-center gap-1 rounded-full bg-lavsoft px-2.5 py-0.5 text-[11px] font-semibold text-lavdeep">
                <BadgeCheck className="h-3 w-3" /> Verified
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="soft-tile p-3">
              <p className="text-[11px] text-muted">Likes per 100 visits</p>
              <p className="mt-0.5 font-serif text-xl font-semibold text-mintdeep">
                {(Number(p.kisses_per_visit) * 100).toFixed(1)}
              </p>
            </div>
            <div className="soft-tile p-3">
              <p className="text-[11px] text-muted">How recently active</p>
              <p className="mt-0.5 font-serif text-xl font-semibold text-ink">
                {Math.round(Number(p.recency_score) * 100)}%
              </p>
            </div>
          </div>

          <div className="rounded-2xl bg-peachsoft p-3.5 text-xs leading-relaxed text-peachdeep">
            <span className="mb-1 flex items-center gap-1.5 font-semibold">
              <Sparkles className="h-3.5 w-3.5" /> What changes here?
            </span>
            Try dragging the slider from <strong>0%</strong> to <strong>100%</strong> to see high-activity
            matches jump past users who only looked good on paper.
          </div>
        </div>

        {/* Live Top 5 list */}
        <div className="space-y-3 lg:col-span-8">
          {rankedTop5.map((cand) => {
            const delta = cand.liveDelta;
            const promoted = delta > 0;
            const demoted = delta < 0;
            return (
              <div
                key={cand.candidate_id}
                className="paper-card flex flex-col gap-3 p-5 transition hover:-translate-y-0.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-sand font-serif text-lg font-bold text-ink">
                      #{cand.liveRank}
                    </div>
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-bold text-ink">
                          {cand.candidate_id}
                        </span>
                        <span className="text-xs text-muted">Age {cand.age}</span>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                            promoted
                              ? "bg-mintsoft text-mintdeep"
                              : demoted
                              ? "bg-peachsoft text-peachdeep"
                              : "bg-sand text-muted"
                          }`}
                        >
                          {promoted ? (
                            <ArrowUp className="h-3 w-3" />
                          ) : demoted ? (
                            <ArrowDown className="h-3 w-3" />
                          ) : (
                            <Minus className="h-3 w-3" />
                          )}
                          {promoted
                            ? `Up ${delta}`
                            : demoted
                            ? `Down ${Math.abs(delta)}`
                            : "Same spot"}
                        </span>
                      </div>
                      <p className="mt-0.5 line-clamp-1 text-xs text-muted">{cand.bio}</p>
                    </div>
                  </div>

                  <div className="flex items-center gap-4 text-right text-xs">
                    <div>
                      <p className="text-[10px] font-medium text-muted">Bio match</p>
                      <p className="font-semibold text-skydeep">
                        {Math.round(cand.nlp_similarity * 100)}%
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] font-medium text-muted">Real activity</p>
                      <p className="font-semibold text-mintdeep">
                        {Math.round(cand.behavior_score * 100)}%
                      </p>
                    </div>
                    <div>
                      <p className="text-[10px] font-medium text-muted">Mix score</p>
                      <p className="font-bold text-ink">
                        {Math.round(cand.blended * 100)}
                      </p>
                    </div>
                  </div>
                </div>

                {/* Soft progress bar */}
                <div className="h-2 w-full overflow-hidden rounded-full bg-sand">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-skyline via-lavline to-mintline transition-all duration-300"
                    style={{ width: `${Math.max(5, Math.min(100, cand.blended * 100))}%` }}
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <p className="text-muted">{explainSimply(cand, delta)}</p>
                  <span
                    className={`shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                      cand.signals.target === 1
                        ? "bg-mintsoft text-mintdeep"
                        : "bg-sand text-muted"
                    }`}
                  >
                    {cand.signals.target === 1 ? "High interest" : "Lower interest"}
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
