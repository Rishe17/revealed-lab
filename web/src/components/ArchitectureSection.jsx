import { useState } from "react";
import { ArrowRight, Check, Copy, Database, Layers, SearchCheck, ShieldAlert } from "lucide-react";

const INSTALL_CMD = `py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"`;

const PIPELINE_CMD = `python pipeline/01_load_data.py
python pipeline/02_nlp_embeddings.py
python pipeline/03_train_dl.py
python pipeline/04_rag_engine.py
python scripts/verify.py`;

const PYTHON_SNIPPET = `import revealed
from revealed.data import load_and_prepare_lovoo
from revealed.nlp import extract_nlp_artifacts
from revealed.models import BehavioralFusionNet
from revealed.rag import build_faiss_index, generate_rag_scenarios`;

function CopyBlock({ title, code }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="lab-subcard overflow-hidden">
      <div className="flex items-center justify-between border-b border-slate-800/80 px-3.5 py-2">
        <span className="font-mono text-[11px] text-slate-400">{title}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] text-slate-300 transition hover:bg-slate-800"
        >
          {copied ? <Check className="h-3 w-3 text-revealed" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-3.5 font-mono text-xs leading-relaxed text-slate-200">
        <code>{code}</code>
      </pre>
    </div>
  );
}

const STAGES = [
  {
    icon: Database,
    title: "1. Lovoo v3 Data",
    subtitle: "src/revealed/data.py",
    detail: "Deduplicates real profiles, computes recency & conversion rates, and enforces stratified 80/20 splits with train-only scalers.",
    color: "text-slate-200",
  },
  {
    icon: Layers,
    title: "2. Hugging Face NLP",
    subtitle: "src/revealed/nlp.py",
    detail: "L2-normalized all-MiniLM-L6-v2 bio embeddings (384d) + CPU-batched SST-2 sentiment polarity & expressiveness.",
    color: "text-stated",
  },
  {
    icon: Layers,
    title: "3. PyTorch Fusion",
    subtitle: "src/revealed/models.py",
    detail: "Dual-branch Text + Behavioral encoders fused with Multi-Head Cross-Attention, sigmoid residual gating, and gradient attribution.",
    color: "text-revealed",
  },
  {
    icon: SearchCheck,
    title: "4. FAISS RAG Ranker",
    subtitle: "src/revealed/rag.py",
    detail: "Exact cosine retrieval (IndexFlatIP) re-ranked by Model B with strictly signal-grounded explanations for 50 scenarios.",
    color: "text-signal",
  },
];

export default function ArchitectureSection({ metadata }) {
  return (
    <section id="architecture" className="scroll-mt-24 space-y-6">
      <div className="space-y-1.5">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-slate-400">
          04 · Architecture, Python Library &amp; Reproducibility
        </p>
        <h2 className="text-2xl font-semibold tracking-tight text-white md:text-3xl">
          Reproducible end-to-end research pipeline
        </h2>
        <p className="max-w-2xl text-sm text-slate-400">
          Packaged as an importable Python library (<span className="font-mono text-slate-200">revealed</span>)
          with thin CLI runners and zero fabricated metrics. Every chart on this page is driven by
          real exported artifacts in <span className="font-mono text-slate-300">web/public/data/</span>.
        </p>
      </div>

      {/* Pipeline flow */}
      <div className="grid gap-3 md:grid-cols-4">
        {STAGES.map((stage, idx) => {
          const Icon = stage.icon;
          return (
            <div key={stage.title} className="relative flex items-stretch">
              <div className="lab-card flex flex-1 flex-col gap-2.5 p-4">
                <div className="flex items-center justify-between">
                  <Icon className={`h-5 w-5 ${stage.color}`} />
                  {idx < STAGES.length - 1 && (
                    <ArrowRight className="hidden h-4 w-4 text-slate-600 md:block" />
                  )}
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-white">{stage.title}</h3>
                  <p className="font-mono text-[11px] text-slate-500">{stage.subtitle}</p>
                </div>
                <p className="text-xs leading-relaxed text-slate-400">{stage.detail}</p>
              </div>
            </div>
          );
        })}
      </div>

      {/* Copyable commands */}
      <div className="grid gap-4 lg:grid-cols-3">
        <CopyBlock title="1 · Setup (Windows PowerShell)" code={INSTALL_CMD} />
        <CopyBlock title="2 · Run Pipeline &amp; Verify" code={PIPELINE_CMD} />
        <CopyBlock title="3 · Import as Python Library" code={PYTHON_SNIPPET} />
      </div>

      {/* Honesty / anti-leakage disclosure */}
      <div className="lab-card flex flex-col gap-3 p-5 md:flex-row md:items-start">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-signal" />
        <div className="space-y-1 text-xs leading-relaxed text-slate-400">
          <p className="font-semibold text-slate-200">
            Methodological Note &amp; Anti-Leakage Disclosure
          </p>
          <p>{metadata?.leakage_note}</p>
          <p className="text-slate-500">
            Embedding model: <span className="font-mono text-slate-300">{metadata?.embedding_model}</span>{" "}
            · Sentiment model: <span className="font-mono text-slate-300">{metadata?.sentiment_model}</span>{" "}
            · Seed: <span className="font-mono text-slate-300">{metadata?.seed}</span>
          </p>
        </div>
      </div>
    </section>
  );
}
