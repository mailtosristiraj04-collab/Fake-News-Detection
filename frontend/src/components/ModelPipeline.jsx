import { motion } from "framer-motion";

const steps = [
  "Input News",
  "Tokenization",
  "BERT Encoder",
  "Classification Head",
  "FAKE / REAL Output",
];

export default function ModelPipeline() {
  return (
    <div className="grid gap-4 md:grid-cols-5">
      {steps.map((step, index) => (
        <motion.div
          key={step}
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ delay: index * 0.08 }}
          className="glass-panel rounded-2xl px-4 py-5 text-center"
        >
          <div className="mx-auto mb-3 flex h-9 w-9 items-center justify-center rounded-full bg-sky-500/20 text-sm font-bold text-sky-300">
            {index + 1}
          </div>
          <p className="text-sm font-semibold text-white">{step}</p>
        </motion.div>
      ))}
    </div>
  );
}

