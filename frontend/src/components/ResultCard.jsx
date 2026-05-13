import { motion } from "framer-motion";

function ProgressBar({ confidence, color }) {
  const percentage = Math.round(confidence * 100);

  return (
    <div className="mt-5">
      <div className="mb-2 flex items-center justify-between text-sm text-slate-300">
        <span>Confidence Score</span>
        <span>{percentage}%</span>
      </div>
      <div className="h-3 overflow-hidden rounded-full bg-slate-800">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${percentage}%` }}
          transition={{ duration: 0.8, ease: "easeOut" }}
          className={`h-full rounded-full ${color}`}
        />
      </div>
    </div>
  );
}

function getConfidenceLabel(confidence) {
  if (confidence >= 0.85) return "High confidence";
  if (confidence >= 0.7) return "Moderate confidence";
  return "Low confidence";
}

export default function ResultCard({ result }) {
  if (!result) return null;

  const isReal = result.prediction === "REAL";
  const cardAccent = isReal ? "from-emerald-400/25 to-emerald-600/5" : "from-rose-400/25 to-rose-600/5";
  const barColor = isReal ? "bg-real" : "bg-fake";
  const textColor = isReal ? "text-emerald-400" : "text-rose-400";
  const confidenceLabel = getConfidenceLabel(result.confidence);

  return (
    <motion.div
      initial={{ opacity: 0, y: 24 }}
      animate={{ opacity: 1, y: 0 }}
      className={`glass-panel gradient-border relative overflow-hidden rounded-3xl bg-gradient-to-br ${cardAccent} p-6`}
    >
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-sm uppercase tracking-[0.25em] text-slate-400">Live Verdict</p>
          <h3 className={`mt-2 text-4xl font-black ${textColor}`}>{result.prediction}</h3>
          <p className="mt-3 text-sm font-medium text-slate-300">{confidenceLabel}</p>
        </div>
        <div className="rounded-2xl border border-slate-700/60 bg-slate-950/50 px-4 py-3 text-right">
          <p className="text-xs uppercase tracking-[0.2em] text-slate-500">Trust Score</p>
          <p className="mt-2 text-2xl font-black text-white">
            {(result.confidence * 100).toFixed(2)}%
          </p>
        </div>
      </div>

      <ProgressBar confidence={result.confidence} color={barColor} />

      <div className="mt-6 grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-700/50 bg-slate-950/35 p-4">
          <p className="text-xs uppercase tracking-[0.2em] text-slate-500">FAKE Probability</p>
          <p className="mt-2 text-lg font-semibold text-white">
            {(result.probabilities.FAKE * 100).toFixed(2)}%
          </p>
        </div>
        <div className="rounded-2xl border border-slate-700/50 bg-slate-950/35 p-4">
          <p className="text-xs uppercase tracking-[0.2em] text-slate-500">REAL Probability</p>
          <p className="mt-2 text-lg font-semibold text-white">
            {(result.probabilities.REAL * 100).toFixed(2)}%
          </p>
        </div>
      </div>

      <div className="mt-6 grid gap-4 md:grid-cols-3">
        <div className="rounded-2xl border border-slate-700/50 bg-slate-950/35 p-4">
          <p className="text-xs uppercase tracking-[0.2em] text-slate-500">Model</p>
          <p className="mt-2 text-lg font-semibold text-white">BERT</p>
        </div>
        <div className="rounded-2xl border border-slate-700/50 bg-slate-950/35 p-4">
          <p className="text-xs uppercase tracking-[0.2em] text-slate-500">Decision</p>
          <p className={`mt-2 text-lg font-semibold ${textColor}`}>{result.prediction}</p>
        </div>
        <div className="rounded-2xl border border-slate-700/50 bg-slate-950/35 p-4">
          <p className="text-xs uppercase tracking-[0.2em] text-slate-500">Signal</p>
          <p className="mt-2 text-lg font-semibold text-white">{confidenceLabel}</p>
        </div>
      </div>

      <div className="mt-6 rounded-2xl border border-slate-700/50 bg-slate-950/35 p-4">
        <p className="text-sm font-semibold text-white">Processed Input</p>
        <p className="mt-3 text-sm leading-6 text-slate-300">{result.processed_text}</p>
      </div>
    </motion.div>
  );
}
