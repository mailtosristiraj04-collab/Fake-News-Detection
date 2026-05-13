import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export default function ComparisonChart({ comparison }) {
  if (!comparison?.length) return null;

  return (
    <div className="glass-panel rounded-3xl p-6">
      <div className="mb-5">
        <p className="text-sm uppercase tracking-[0.25em] text-slate-400">Model Comparison</p>
        <h3 className="mt-2 text-2xl font-bold text-white">Logistic Regression vs MLP vs BERT</h3>
      </div>
      <div className="h-[340px]">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={comparison}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
            <XAxis dataKey="name" stroke="#94a3b8" />
            <YAxis stroke="#94a3b8" domain={[0, 1]} />
            <Tooltip
              contentStyle={{
                backgroundColor: "#020617",
                border: "1px solid rgba(148,163,184,0.2)",
                borderRadius: "16px",
                color: "#e2e8f0",
              }}
            />
            <Legend />
            <Bar dataKey="accuracy" fill="#60a5fa" radius={[8, 8, 0, 0]} />
            <Bar dataKey="f1_score" fill="#22c55e" radius={[8, 8, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

