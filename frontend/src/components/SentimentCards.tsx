import type { Sentiment } from "@/lib/types";

export function SentimentCards({ sentiments }: { sentiments: Sentiment[] }) {
  return (
    <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {sentiments.map((item) => (
        <div key={item.symbol} className="glass rounded-2xl p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-xl font-semibold">${item.symbol}</h3>
            <span className="rounded-full bg-slate-900 px-2.5 py-1 text-xs capitalize text-slate-300">{item.sentiment_label}</span>
          </div>
          <p className={`mt-4 text-4xl font-bold ${item.sentiment_score >= 0 ? "text-emerald-300" : "text-rose-300"}`}>
            {item.sentiment_score.toFixed(2)}
          </p>
          <div className="mt-4 grid grid-cols-3 gap-2 text-center text-xs text-slate-300">
            <span className="rounded-xl bg-emerald-400/10 py-2">{item.bullish_count} bull</span>
            <span className="rounded-xl bg-rose-400/10 py-2">{item.bearish_count} bear</span>
            <span className="rounded-xl bg-slate-400/10 py-2">{item.neutral_count} flat</span>
          </div>
        </div>
      ))}
    </section>
  );
}
