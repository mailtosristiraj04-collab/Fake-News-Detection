import { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import LoadingSpinner from "../components/LoadingSpinner";
import ResultCard from "../components/ResultCard";
import { fetchHealth, fetchModelInfo, predictFromUrl, predictNews } from "../services/api";

const initialForm = {
  headline: "",
  text: "",
  url: "",
};

const sampleCards = [
  {
    label: "Official Report",
    forms: [
      {
        headline: "Election commission updates official voter centers",
        text: "The election commission posted an official update describing new polling stations, identity checks, and timelines for voters across the state.",
        url: "",
      },
      {
        headline: "City Hall announces upcoming infrastructure maintenance schedule",
        text: "The department of public works detailed a comprehensive plan for road repairs, water line inspections, and bridge reinforcements starting next month.",
        url: "",
      },
      {
        headline: "Department of Health releases annual public well-being statistical review",
        text: "Health officials published the yearly report analyzing disease prevalence, vaccination rates, and hospital capacity across all major counties with actionable insights.",
        url: "",
      },
      {
        headline: "Central Bank outlines revised interest rate policies for the upcoming quarter",
        text: "Financial regulators announced a modest adjustment to baseline interest rates, citing inflation metrics and broader economic stabilization efforts in the recent fiscal period.",
        url: "",
      },
      {
        headline: "Public Transportation Authority proposes new fare structure and route expansion",
        text: "Transit authorities presented a formal proposal altering ticket pricing while simultaneously promising expanded bus and train services to underserved neighborhoods by year's end.",
        url: "",
      }
    ],
  },
  {
    label: "Research News",
    forms: [
      {
        headline: "University team publishes new climate adaptation report",
        text: "A university research group published a data-backed climate report with adaptation guidance for flood-prone regions and local planning offices.",
        url: "",
      },
      {
        headline: "Clinical trial reveals promising results for novel Alzheimer's treatment",
        text: "Researchers reported significant cognitive stabilization in early-stage patients after a phase 2 trial of a newly developed therapeutic compound targeting amyloid plaques.",
        url: "",
      },
      {
        headline: "Astronomers discover potential Earth-like exoplanet in habitable zone",
        text: "Using advanced telescope arrays, a global team of astronomers identified a rocky planet displaying spectroscopic signatures that could indicate atmospheric water vapor.",
        url: "",
      },
      {
        headline: "Study indicates direct link between green space proximity and reduced stress levels",
        text: "A comprehensive sociological study demonstrated that residents living within walking distance of public parks exhibit measurably lower cortisol levels and reported anxiety.",
        url: "",
      },
      {
        headline: "Materials scientists develop highly efficient biodegradable plastic alternative",
        text: "Engineers successfully synthesized a new composite material derived from agricultural waste that matches the durability of commercial plastics but decomposes in marine environments within months.",
        url: "",
      }
    ],
  },
  {
    label: "Conspiracy Claim",
    forms: [
      {
        headline: "Celebrity controls weather with hidden machine",
        text: "A viral post claims a celebrity has a secret machine used to control storms around the world, but it provides no verified evidence or official source.",
        url: "",
      },
      {
        headline: "Microchips discovered in ordinary tap water supply across major cities",
        text: "According to anonymous online forums, government agencies are secretly injecting microscopic tracking devices directly into the municipal water system to monitor citizens.",
        url: "",
      },
      {
        headline: "Moon landing footage definitively proven to be a Hollywood production",
        text: "A self-proclaimed expert analyzed the shadows in the Apollo 11 photographs and concluded they were lit by studio spotlights, entirely fabricating the lunar mission.",
        url: "",
      },
      {
        headline: "Secret subterranean lizard people orchestrating global financial crisis",
        text: "A leaked manifesto suggests that a covert society of reptilian humanoids living beneath the Earth's crust is deliberately collapsing international stock markets for their own gain.",
        url: "",
      },
      {
        headline: "5G cell towers are actually mind-control transmitters activating dormant viruses",
        text: "Viral videos circulating on social media insist that the new telecommunications infrastructure is designed not for data transfer, but to emit frequencies that alter human thoughts and trigger illnesses.",
        url: "",
      }
    ],
  },
];

export default function HomePage() {
  const [form, setForm] = useState(initialForm);
  const [mode, setMode] = useState("text");
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [sampleIndices, setSampleIndices] = useState({
    "Official Report": 0,
    "Research News": 0,
    "Conspiracy Claim": 0,
  });

  useEffect(() => {
    async function bootstrap() {
      try {
        const [healthData, modelInfoData] = await Promise.all([fetchHealth(), fetchModelInfo()]);
        setHealth(healthData);
        setModelInfo(modelInfoData);
      } catch (err) {
        setError(
          err?.response?.data?.detail ||
          "Unable to reach the backend right now. Start the FastAPI server and refresh."
        );
      }
    }

    bootstrap();
  }, []);

  const topModel = useMemo(() => {
    if (!modelInfo?.comparison?.length) return "BERT";
    return [...modelInfo.comparison].sort((a, b) => b.f1_score - a.f1_score)[0]?.name || "BERT";
  }, [modelInfo]);

  const wordCount = useMemo(
    () => form.text.trim().split(/\s+/).filter(Boolean).length,
    [form.text]
  );

  async function handleSubmit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response =
        mode === "url" && form.url.trim()
          ? await predictFromUrl(form.url.trim())
          : await predictNews({
            headline: form.headline,
            text: form.text.trim() || form.headline.trim(),
          });

      setResult(response);
      setHistory((current) =>
        [
          {
            id: Date.now(),
            prediction: response.prediction,
            confidence: response.confidence,
            preview: (form.headline || form.text || form.url).slice(0, 80),
          },
          ...current,
        ].slice(0, 5)
      );
    } catch (err) {
      setError(
        err?.response?.data?.detail ||
        "Prediction failed. Make sure the backend is running and the BERT model is trained."
      );
    } finally {
      setLoading(false);
    }
  }

  function updateField(event) {
    const { name, value } = event.target;
    setForm((current) => ({ ...current, [name]: value }));
  }

  function loadSample(sample) {
    setMode("text");
    setError("");
    const currentIndex = sampleIndices[sample.label] || 0;
    setForm(sample.forms[currentIndex]);
    setSampleIndices((prev) => ({
      ...prev,
      [sample.label]: (currentIndex + 1) % sample.forms.length,
    }));
  }

  return (
    <div className="min-h-screen text-ink">
      <section className="mx-auto max-w-7xl px-6 py-8 md:px-8">
        <motion.div
          initial={{ opacity: 0, y: 28 }}
          animate={{ opacity: 1, y: 0 }}
          className="glass-panel rounded-[32px] p-8 md:p-10"
        >
          <div className="grid items-center gap-10 lg:grid-cols-[1.05fr_0.95fr]">
            <div>
              <p className="mb-4 inline-flex rounded-full border border-sky-400/20 bg-sky-400/10 px-4 py-2 text-xs font-semibold uppercase tracking-[0.3em] text-sky-300">
                BERT Deep Learning Detector
              </p>
              <h1 className="max-w-3xl text-4xl font-black leading-tight text-white md:text-6xl">
                AI Fake News Detector
              </h1>
              <p className="mt-6 max-w-2xl text-lg leading-8 text-slate-300">
                Drop in an article, try live samples, or analyze a URL and get a cleaner credibility decision with confidence scoring.
              </p>
              <div className="mt-8 flex flex-wrap gap-3">
                {sampleCards.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    onClick={() => loadSample(sample)}
                    className="rounded-full border border-slate-700 bg-slate-950/45 px-4 py-2 text-xs font-semibold uppercase tracking-[0.18em] text-slate-300 transition hover:border-sky-400 hover:text-white"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="rounded-[28px] border border-slate-700/60 bg-slate-950/45 p-5 shadow-glow">
              <div className="rounded-[24px] border border-slate-700/60 bg-gradient-to-br from-slate-900 to-slate-950 p-5">
                <div className="flex items-start justify-between">
                  <div>
                    <p className="text-xs uppercase tracking-[0.25em] text-slate-500">Command Center</p>
                    <h3 className="mt-3 text-2xl font-black text-white">{topModel}</h3>
                  </div>
                  <span
                    className={`rounded-full px-3 py-1 text-xs font-semibold ${health?.model_loaded
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-amber-500/15 text-amber-300"
                      }`}
                  >
                    {health?.model_loaded ? "Live" : "Offline"}
                  </span>
                </div>

                <div className="mt-5 grid gap-3">
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/70 px-4 py-3">
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-slate-400">Current input</span>
                      <span className="text-sm font-semibold text-white">{wordCount} words</span>
                    </div>
                  </div>
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/70 px-4 py-3">
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-slate-400">Recent checks</span>
                      <span className="text-sm font-semibold text-white">{history.length}</span>
                    </div>
                  </div>
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/70 px-4 py-3">
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-slate-400">Mode</span>
                      <span className="text-sm font-semibold text-white">
                        {mode === "url" ? "URL Analysis" : "Text Analysis"}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </motion.div>
      </section>

      <main className="mx-auto max-w-7xl space-y-16 px-6 pb-20 md:px-8">
        <section className="grid gap-8 lg:grid-cols-[1.08fr_0.92fr]">
          <div className="glass-panel rounded-[32px] p-7 md:p-8">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-sm uppercase tracking-[0.25em] text-slate-400">Interactive Workspace</p>
                <h2 className="mt-2 text-3xl font-bold text-white">Analyze News</h2>
              </div>
              <div className="flex rounded-2xl border border-slate-700/70 bg-slate-950/60 p-1">
                <button
                  type="button"
                  onClick={() => setMode("text")}
                  className={`rounded-xl px-4 py-2 text-sm font-semibold transition ${mode === "text" ? "bg-sky-500 text-white" : "text-slate-300"
                    }`}
                >
                  Paste Text
                </button>
                <button
                  type="button"
                  onClick={() => setMode("url")}
                  className={`rounded-xl px-4 py-2 text-sm font-semibold transition ${mode === "url" ? "bg-sky-500 text-white" : "text-slate-300"
                    }`}
                >
                  Analyze URL
                </button>
              </div>
            </div>

            <form onSubmit={handleSubmit} className="mt-8 space-y-5">
              <div>
                <label className="mb-2 block text-sm font-semibold text-slate-200">Headline</label>
                <input
                  name="headline"
                  value={form.headline}
                  onChange={updateField}
                  placeholder="Optional article headline"
                  className="w-full rounded-2xl border border-slate-700 bg-slate-950/60 px-4 py-3 text-white outline-none transition focus:border-sky-400"
                />
              </div>

              {mode === "text" ? (
                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <label className="block text-sm font-semibold text-slate-200">News Text</label>
                    <span className="text-xs text-slate-400">{wordCount} words</span>
                  </div>
                  <textarea
                    name="text"
                    value={form.text}
                    onChange={updateField}
                    rows={12}
                    placeholder="Paste the full article text here..."
                    className="w-full rounded-2xl border border-slate-700 bg-slate-950/60 px-4 py-3 text-white outline-none transition focus:border-sky-400"
                  />
                </div>
              ) : (
                <div>
                  <label className="mb-2 block text-sm font-semibold text-slate-200">Article URL</label>
                  <input
                    name="url"
                    value={form.url}
                    onChange={updateField}
                    placeholder="https://example.com/article"
                    className="w-full rounded-2xl border border-slate-700 bg-slate-950/60 px-4 py-3 text-white outline-none transition focus:border-sky-400"
                  />
                </div>
              )}

              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-2xl bg-gradient-to-r from-sky-500 to-cyan-400 px-6 py-4 text-sm font-bold uppercase tracking-[0.25em] text-white transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-60"
              >
                Detect
              </button>
            </form>

            <div className="mt-6 grid gap-3 sm:grid-cols-3">
              <div className="rounded-2xl border border-slate-700/60 bg-slate-950/40 px-4 py-3">
                <p className="text-xs uppercase tracking-[0.18em] text-slate-500">Best Model</p>
                <p className="mt-2 text-lg font-bold text-white">{topModel}</p>
              </div>
              <div className="rounded-2xl border border-slate-700/60 bg-slate-950/40 px-4 py-3">
                <p className="text-xs uppercase tracking-[0.18em] text-slate-500">Backend</p>
                <p className="mt-2 text-lg font-bold text-white">
                  {health?.model_loaded ? "Connected" : "Missing"}
                </p>
              </div>
              <div className="rounded-2xl border border-slate-700/60 bg-slate-950/40 px-4 py-3">
                <p className="text-xs uppercase tracking-[0.18em] text-slate-500">Words</p>
                <p className="mt-2 text-lg font-bold text-white">{wordCount}</p>
              </div>
            </div>

            <div className="mt-5 space-y-3">
              {loading && <LoadingSpinner />}
              {error && (
                <div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
                  {error}
                </div>
              )}
            </div>
          </div>

          <div className="space-y-6">
            <ResultCard result={result} />

            <div className="glass-panel rounded-3xl p-6">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <p className="text-sm uppercase tracking-[0.25em] text-slate-400">Recent Checks</p>
                  <h3 className="mt-2 text-2xl font-bold text-white">Session History</h3>
                </div>
                <div className="rounded-2xl border border-slate-700/60 bg-slate-950/40 px-4 py-3">
                  <p className="text-xs uppercase tracking-[0.18em] text-slate-500">Last Result</p>
                  <p className="mt-2 text-xl font-black text-white">
                    {result ? `${Math.round(result.confidence * 100)}%` : "--"}
                  </p>
                </div>
              </div>

              <div className="mt-5 space-y-3">
                {history.length === 0 ? (
                  <p className="text-sm text-slate-400">No checks yet. Run an analysis to populate this panel.</p>
                ) : (
                  history.map((item) => (
                    <div
                      key={item.id}
                      className="flex items-center justify-between rounded-2xl border border-slate-700/60 bg-slate-950/40 px-4 py-3"
                    >
                      <div className="min-w-0">
                        <p className="truncate text-sm text-slate-200">{item.preview || "Untitled article"}</p>
                        <p className="mt-1 text-xs text-slate-500">
                          {Math.round(item.confidence * 100)}% confidence
                        </p>
                      </div>
                      <span
                        className={`rounded-full px-3 py-1 text-xs font-semibold ${item.prediction === "REAL"
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-rose-500/15 text-rose-300"
                          }`}
                      >
                        {item.prediction}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
