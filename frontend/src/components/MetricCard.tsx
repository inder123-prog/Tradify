type Props = {
  label: string;
  value: string;
  tone?: "bullish" | "bearish" | "neutral";
};

export function MetricCard({ label, value, tone = "neutral" }: Props) {
  const toneClass =
    tone === "bullish" ? "text-emerald-300" : tone === "bearish" ? "text-rose-300" : "text-sky-200";
  return (
    <div className="glass rounded-2xl p-5 shadow-glow">
      <p className="text-sm uppercase tracking-[0.28em] text-slate-400">{label}</p>
      <p className={`mt-3 text-3xl font-semibold ${toneClass}`}>{value}</p>
    </div>
  );
}
