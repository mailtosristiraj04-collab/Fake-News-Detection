import { motion } from "framer-motion";

export default function SectionHeading({ eyebrow, title, description }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true }}
      transition={{ duration: 0.5 }}
      className="max-w-3xl"
    >
      <p className="mb-3 text-sm font-semibold uppercase tracking-[0.35em] text-sky-300">
        {eyebrow}
      </p>
      <h2 className="text-3xl font-bold text-white md:text-4xl">{title}</h2>
      <p className="mt-4 text-base leading-7 text-slate-300 md:text-lg">{description}</p>
    </motion.div>
  );
}

