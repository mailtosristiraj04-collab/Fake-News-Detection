const items = [
  {
    title: "Transformer-Based Deep Learning",
    text: "The detector uses BERT with PyTorch, so this project demonstrates real deep learning for NLP instead of relying only on handcrafted ML features.",
  },
  {
    title: "FastAPI Prediction Service",
    text: "The backend exposes production-style endpoints for prediction, health checks, model metadata, URL-based analysis, and batch processing.",
  },
  {
    title: "College Demo Friendly",
    text: "The interface highlights the prediction, confidence score, pipeline explanation, and model comparison section for presentations and viva questions.",
  },
];

export default function FeatureGrid() {
  return (
    <div className="grid gap-5 md:grid-cols-3">
      {items.map((item) => (
        <div key={item.title} className="glass-panel rounded-3xl p-6">
          <h3 className="text-xl font-semibold text-white">{item.title}</h3>
          <p className="mt-3 text-sm leading-7 text-slate-300">{item.text}</p>
        </div>
      ))}
    </div>
  );
}

