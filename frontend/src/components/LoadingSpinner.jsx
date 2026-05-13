import { motion } from "framer-motion";

export default function LoadingSpinner() {
  return (
    <div className="flex items-center gap-3 rounded-2xl border border-slate-700/60 bg-slate-900/70 px-4 py-3 text-sm text-slate-300">
      <motion.div
        animate={{ rotate: 360 }}
        transition={{ repeat: Infinity, ease: "linear", duration: 1 }}
        className="h-5 w-5 rounded-full border-2 border-slate-600 border-t-sky-400"
      />
      Deep learning model is analyzing the article...
    </div>
  );
}

