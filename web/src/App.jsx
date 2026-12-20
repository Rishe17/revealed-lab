import { useEffect, useState } from "react";
import { AlertCircle, ExternalLink, Github, Heart, Loader2 } from "lucide-react";
import TelemetrySection from "./components/TelemetrySection.jsx";
import BenchmarkSection from "./components/BenchmarkSection.jsx";
import RagLabSection from "./components/RagLabSection.jsx";
import ArchitectureSection from "./components/ArchitectureSection.jsx";

export default function App() {
  const [metrics, setMetrics] = useState(null);
  const [scenarios, setScenarios] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    async function loadArtifacts() {
      try {
        const base = import.meta.env.BASE_URL;
        const [mRes, sRes] = await Promise.all([
          fetch(`${base}data/metrics.json`),
          fetch(`${base}data/scenarios.json`),
        ]);
        if (!mRes.ok || !sRes.ok) {
          throw new Error(
            `Could not load the experiment data (metrics: ${mRes.status}, scenarios: ${sRes.status}).`
          );
        }
        const [mJson, sJson] = await Promise.all([mRes.json(), sRes.json()]);
        if (active) {
          setMetrics(mJson);
          setScenarios(sJson);
          setError(null);
        }
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (active) setLoading(false);
      }
    }
    loadArtifacts();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen">
      {/* Top nav */}
      <header className="sticky top-0 z-40 border-b border-line/80 bg-cream/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3.5">
          <a href="#top" className="flex items-center gap-2 text-base font-semibold text-ink">
            <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-mintsoft text-mintdeep ring-1 ring-mintline/30">
              <Heart className="h-4 w-4 fill-mintline/40" />
            </span>
            <span className="font-serif tracking-tight">revealed</span>
          </a>

          <nav className="hidden items-center gap-6 text-sm font-medium text-muted md:flex">
            <a href="#telemetry" className="transition hover:text-ink">What We Found</a>
            <a href="#benchmark" className="transition hover:text-ink">Which Model Wins</a>
            <a href="#rag-lab" className="transition hover:text-ink">Try the Matchmaker</a>
            <a href="#architecture" className="transition hover:text-ink">How It&apos;s Built</a>
          </nav>

          <a
            href="https://github.com/Rishe17/revealed-lab"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-full border border-line bg-white px-3.5 py-1.5 text-xs font-semibold text-ink shadow-sm transition hover:bg-sand"
          >
            <Github className="h-3.5 w-3.5" />
            Code
            <ExternalLink className="h-3 w-3 text-muted" />
          </a>
        </div>
      </header>

      <main id="top" className="mx-auto max-w-6xl space-y-20 px-5 py-12 md:py-16">
        {/* Hero */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 rounded-full border border-lavline/40 bg-lavsoft px-3.5 py-1 text-xs font-semibold text-lavdeep">
            A small experiment on real dating-app data
          </div>

          <h1 className="max-w-3xl font-serif text-4xl font-semibold leading-[1.12] tracking-tight text-ink md:text-6xl">
            What people <span className="underline decoration-mintline/70 decoration-[5px] underline-offset-4">do</span>{" "}
            beats what they write in their{" "}
            <span className="underline decoration-skyline/70 decoration-[5px] underline-offset-4">bio</span>.
          </h1>

          <p className="max-w-2xl text-base leading-relaxed text-muted md:text-lg">
            Dating apps love matching people by profile text. We tested that idea on{" "}
            <strong className="font-semibold text-ink">
              {metrics ? metrics.metadata.n_users.toLocaleString() : "thousands of"} real,
              anonymous profiles
            </strong>{" "}
            to see what predicts actual interest better: cute bios, or how people really behave.
          </p>

          {metrics && (
            <div className="grid gap-3.5 pt-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-2xl border border-line bg-white p-4 shadow-paper">
                <p className="text-xs font-medium text-muted">Real profiles studied</p>
                <p className="mt-1 font-serif text-3xl font-semibold text-ink">
                  {metrics.metadata.n_users.toLocaleString()}
                </p>
                <p className="mt-0.5 text-xs text-muted">Anonymous Lovoo users</p>
              </div>

              <div className="rounded-2xl border border-mintline/35 bg-mintsoft p-4">
                <p className="text-xs font-medium text-mintdeep">Prediction jump</p>
                <p className="mt-1 font-serif text-3xl font-semibold text-mintdeep">
                  {metrics.models.static_nlp.test.roc_auc.toFixed(2)} →{" "}
                  {metrics.models.behavioral_fusion.test.roc_auc.toFixed(2)}
                </p>
                <p className="mt-0.5 text-xs text-mintdeep/80">Bios only vs. with habits</p>
              </div>

              <div className="rounded-2xl border border-skyline/35 bg-skysoft p-4">
                <p className="text-xs font-medium text-skydeep">Match tests to try</p>
                <p className="mt-1 font-serif text-3xl font-semibold text-skydeep">
                  {metrics.rag_summary.n_scenarios}
                </p>
                <p className="mt-0.5 text-xs text-skydeep/80">
                  Avg shift: {metrics.rag_summary.avg_rank_shift.toFixed(1)} spots
                </p>
              </div>

              <div className="rounded-2xl border border-peachline/35 bg-peachsoft p-4">
                <p className="text-xs font-medium text-peachdeep">Top-5 match quality</p>
                <p className="mt-1 font-serif text-3xl font-semibold text-peachdeep">
                  {Math.round(metrics.rag_summary.ndcg_at_5_fusion * 100)}%
                </p>
                <p className="mt-0.5 text-xs text-peachdeep/80">
                  Up from {Math.round(metrics.rag_summary.ndcg_at_5_nlp * 100)}% with bios
                </p>
              </div>
            </div>
          )}
        </section>

        {loading && (
          <div className="paper-card flex flex-col items-center justify-center gap-3 py-20 text-muted">
            <Loader2 className="h-6 w-6 animate-spin text-mintline" />
            <p className="text-sm">Loading the real numbers…</p>
          </div>
        )}

        {!loading && error && (
          <div className="paper-card flex flex-col items-center justify-center gap-3 border-peachline/50 py-14 text-center">
            <AlertCircle className="h-6 w-6 text-peachdeep" />
            <p className="text-sm font-semibold text-ink">Couldn&apos;t load the data files</p>
            <p className="max-w-lg text-xs text-muted">{error}</p>
            <p className="text-xs text-muted">Regenerate the JSON artifacts by running:</p>
            <code className="rounded-xl border border-line bg-sand px-3 py-1.5 font-mono text-xs text-ink">
              python pipeline/04_rag_engine.py
            </code>
          </div>
        )}

        {!loading && !error && metrics && scenarios && (
          <>
            <TelemetrySection telemetry={metrics.telemetry_explorer} metadata={metrics.metadata} />
            <BenchmarkSection
              models={metrics.models}
              lift={metrics.lift}
              attribution={metrics.feature_attribution}
            />
            <RagLabSection scenariosPayload={scenarios} ragSummary={metrics.rag_summary} />
            <ArchitectureSection metadata={metrics.metadata} />
          </>
        )}
      </main>

      <footer className="border-t border-line bg-sand/50 py-8 text-center text-xs text-muted">
        <div className="mx-auto max-w-6xl px-5">
          Revealed Lab · A personal data experiment on anonymous Lovoo profiles · Built with Python,
          PyTorch, Hugging Face, FAISS, and React.
        </div>
      </footer>
    </div>
  );
}
