import { useState } from "react";
import { Check, Copy, Database, HeartHandshake, MessageSquareText, Search } from "lucide-react";

const INSTALL_CMD = `py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -e ".[dev]"`;

const PIPELINE_CMD = `python pipeline/01_load_data.py
python pipeline/02_nlp_embeddings.py
python pipeline/03_train_dl.py
python pipeline/04_rag_engine.py`;

const PYTHON_SNIPPET = `import revealed
from revealed.data import (
  load_and_prepare_lovoo,
)
from revealed.nlp import extract_nlp_artifacts
from revealed.models import BehavioralFusionNet`;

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
    <div className="overflow-hidden rounded-2xl border border-line bg-white shadow-sm">
      <div className="flex items-center justify-between border-b border-line bg-sand/60 px-4 py-2">
        <span className="text-xs font-semibold text-ink">{title}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-0.5 text-[11px] font-semibold text-ink ring-1 ring-line transition hover:bg-mintsoft hover:text-mintdeep"
        >
          {copied ? <Check className="h-3 w-3 text-mintdeep" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-4 font-mono text-[11.5px] leading-relaxed text-ink">
        <code>{code}</code>
      </pre>
    </div>
  );
}

const buildSteps = (nUsers) => [
  {
    icon: Database,
    title: "1. Clean real profiles",
    detail: `We load ${nUsers ? nUsers.toLocaleString() : "the"} anonymous Lovoo users, strip out bot/system accounts, and remove social handles.`,
    cardBg: "bg-skysoft border-skyline/30",
    iconColor: "text-skydeep",
  },
  {
    icon: MessageSquareText,
    title: "2. Read the bios",
    detail: "A Hugging Face language model turns each bio into numbers and checks its overall mood.",
    cardBg: "bg-lavsoft border-lavline/30",
    iconColor: "text-lavdeep",
  },
  {
    icon: HeartHandshake,
    title: "3. Compare two models",
    detail: "We train one PyTorch model on bios alone and a second that combines bios with real habits.",
    cardBg: "bg-mintsoft border-mintline/30",
    iconColor: "text-mintdeep",
  },
  {
    icon: Search,
    title: "4. Search & re-rank",
    detail: "FAISS grabs the 10 closest bios, then our habit-aware model puts the most active ones on top.",
    cardBg: "bg-peachsoft border-peachline/30",
    iconColor: "text-peachdeep",
  },
];

export default function ArchitectureSection({ metadata }) {
  const steps = buildSteps(metadata?.n_users);
  return (
    <section id="architecture" className="scroll-mt-24 space-y-6">
      <div className="space-y-1.5">
        <span className="inline-block rounded-full bg-lavsoft px-3 py-0.5 text-xs font-semibold text-lavdeep">
          Part 4 · How it&apos;s built
        </span>
        <h2 className="font-serif text-3xl font-semibold tracking-tight text-ink">
          Every number comes from real code you can run
        </h2>
        <p className="max-w-2xl text-sm leading-relaxed text-muted">
          No made-up charts or demo fakes. Everything is packaged as a small Python library (
          <code className="rounded bg-sand px-1.5 py-0.5 font-mono text-xs text-ink">revealed</code>
          ) that saves real JSON results straight into this site.
        </p>
      </div>

      <div className="grid gap-3.5 md:grid-cols-2 lg:grid-cols-4">
        {steps.map((step) => {
          const Icon = step.icon;
          return (
            <div
              key={step.title}
              className={`rounded-3xl border p-5 ${step.cardBg}`}
            >
              <div className={`mb-3 inline-flex h-10 w-10 items-center justify-center rounded-2xl bg-white/85 ${step.iconColor}`}>
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="text-sm font-bold text-ink">{step.title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-ink/75">{step.detail}</p>
            </div>
          );
        })}
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <CopyBlock title="1 · Set up (PowerShell)" code={INSTALL_CMD} />
        <CopyBlock title="2 · Run the whole thing" code={PIPELINE_CMD} />
        <CopyBlock title="3 · Use in Python" code={PYTHON_SNIPPET} />
      </div>

      <div className="rounded-3xl border border-lavline/30 bg-lavsoft/70 p-5 text-xs leading-relaxed text-lavdeep md:text-sm">
        <strong className="font-semibold text-ink">A quick note on fairness &amp; privacy:</strong>{" "}
        Raw user data never gets uploaded to GitHub, user IDs are randomized, and social handles are
        scrubbed out. Also, because this snapshot was captured at one point in time, we always show
        both the full model <em>and</em> the stricter test without likes-per-visit numbers so nothing
        is overstated.
        {metadata?.seed && (
          <span className="mt-2 block text-[11px] text-lavdeep/80">
            Reproducibility seed: {metadata.seed} · Bio model: {metadata.embedding_model} · Mood
            model: {metadata.sentiment_model}
          </span>
        )}
      </div>
    </section>
  );
}
