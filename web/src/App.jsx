import { useEffect, useState } from "react";
import { Activity, AlertTriangle, ExternalLink, Github, Loader2 } from "lucide-react";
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
            `Failed to load pipeline artifacts (metrics: ${mRes.status}, scenarios: ${sRes.status}).`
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
      {/* Top navigation */}
      <header className="sticky top-0 z-40 border-b border-slate-800/70 bg-ink-950/80 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-3.5">
          <a href="#top" className="flex items-center gap-2.5 text-sm font-semibold text-white">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-stated/30 to-revealed/30 ring-1 ring-revealed/40">
              <Activity className="h-4 w-4 text-revealed" />
            </span>
            <span>revealed<span className="text-slate-500">.lab</span></span>
          </a>

          <nav className="hidden items-center gap-6 text-xs font-medium text-slate-400 md:flex">
            <a href="#telemetry" className="transition hover:text-white">Telemetry</a>
            <a href="#benchmark" className="transition hover:text-white">PyTorch Benchmark</a>
            <a href="#rag-lab" className="transition hover:text-white">RAG Re-Ranker</a>
            <a href="#architecture" className="transition hover:text-white">Architecture</a>
          </nav>

          <a
            href="https://github.com/rishe17/revealed-lab"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-ink-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:text-white"
          >
            <Github className="h-3.5 w-3.5" />
            Source
            <ExternalLink className="h-3 w-3 text-slate-500" />
          </a>
        </div>
      </header>

      <main id="top" className="mx-auto max-w-7xl space-y-20 px-5 py-12 md:py-16">
        {/* Hero */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 rounded-full border border-revealed/30 bg-revealed/10 px-3 py-1 font-mono text-[11px] uppercase tracking-wider text-revealed">
            Independent AI Research Lab · Lovoo v3 · Hugging Face · PyTorch · FAISS
          </div>
          <h1 className="max-w-4xl text-4xl font-semibold tracking-tight text-white md:text-5xl lg:text-6xl">
            Revealed preferences outperform{" "}
            <span className="bg-gradient-to-r from-stated to-revealed bg-clip-text text-transparent">
              static bios
            </span>{" "}
            in matchmaking.
          </h1>
          <p className="max-w-2xl text-base leading-relaxed text-slate-400">
            An interactive, reproducible benchmark comparing self-reported profile text against
            real-world behavioral telemetry using Hugging Face sentence embeddings, a Dual-Branch
            PyTorch Cross-Attention Fusion network, and FAISS RAG re-ranking.
          </p>

          {metrics && (
            <div className="grid gap-3 pt-2 sm:grid-cols-2 lg:grid-cols-4">
              <div className="lab-card p-4">
                <p className="font-mono text-[11px] uppercase text-slate-500">Real Profiles</p>
                <p className="mt-1 font-mono text-2xl font-bold text-white">
                  {metrics.metadata.n_users.toLocaleString()}
                </p>
                <p className="text-xs text-slate-400">Anonymized Lovoo v3 cohort</p>
              </div>
              <div className="lab-card p-4">
                <p className="font-mono text-[11px] uppercase text-slate-500">ROC-AUC Lift</p>
                <p className="mt-1 font-mono text-2xl font-bold text-revealed">
                  {metrics.lift.roc_auc_delta >= 0 ? "+" : ""}
                  {metrics.lift.roc_auc_delta.toFixed(4)}
                </p>
                <p className="text-xs text-slate-400">
                  {metrics.models.static_nlp.test.roc_auc.toFixed(3)} →{" "}
                  {metrics.models.behavioral_fusion.test.roc_auc.toFixed(3)}
                </p>
              </div>
              <div className="lab-card p-4">
                <p className="font-mono text-[11px] uppercase text-slate-500">RAG Scenarios</p>
                <p className="mt-1 font-mono text-2xl font-bold text-stated">
                  {metrics.rag_summary.n_scenarios}
                </p>
                <p className="text-xs text-slate-400">
                  Avg rank shift {metrics.rag_summary.avg_rank_shift.toFixed(2)} places
                </p>
              </div>
              <div className="lab-card p-4">
                <p className="font-mono text-[11px] uppercase text-slate-500">NDCG@5 (RAG)</p>
                <p className="mt-1 font-mono text-2xl font-bold text-signal">
                  {metrics.rag_summary.ndcg_at_5_fusion.toFixed(3)}
                </p>
                <p className="text-xs text-slate-400">
                  vs {metrics.rag_summary.ndcg_at_5_nlp.toFixed(3)} pure NLP
                </p>
              </div>
            </div>
          )}
        </section>

        {loading && (
          <div className="lab-card flex flex-col items-center justify-center gap-3 py-20 text-slate-400">
            <Loader2 className="h-6 w-6 animate-spin text-revealed" />
            <p className="text-sm">Loading real Hugging Face, PyTorch, and FAISS artifacts…</p>
          </div>
        )}

        {!loading && error && (
          <div className="lab-card flex flex-col items-center justify-center gap-3 border-amber-500/30 py-14 text-center">
            <AlertTriangle className="h-6 w-6 text-signal" />
            <p className="text-sm font-semibold text-white">Pipeline artifacts unavailable</p>
            <p className="max-w-lg text-xs text-slate-400">{error}</p>
            <code className="rounded-lg bg-ink-950 px-3 py-1.5 font-mono text-xs text-slate-300">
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

      <footer className="border-t border-slate-800/80 py-8 text-center text-xs text-slate-500">
        <div className="mx-auto max-w-7xl px-5">
          Revealed Lab · Independent research exploration using anonymized Lovoo v3 data ·
          Built with Hugging Face, PyTorch, FAISS, React &amp; Vite.
        </div>
      </footer>
    </div>
  );
}
