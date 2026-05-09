import type { TrendingTicker } from "@/lib/types";

export function TrendingTickers({ tickers }: { tickers: TrendingTicker[] }) {
  return (
    <section className="glass rounded-3xl p-6">
      <p className="text-sm uppercase tracking-[0.28em] text-slate-400">Trending</p>
      <h2 className="mt-1 text-2xl font-semibold">Most-mentioned tickers</h2>
      <div className="mt-5 space-y-3">
        {tickers.map((ticker) => (
          <div key={ticker.symbol} className="rounded-2xl bg-slate-950/35 p-4">
            <div className="flex items-center justify-between">
              <span className="text-xl font-semibold">${ticker.symbol}</span>
              <span className="text-sm text-slate-300">{ticker.mentions} mentions</span>
            </div>
            <div className="mt-3 h-2 rounded-full bg-slate-800">
              <div
                className={`h-2 rounded-full ${ticker.sentiment_score >= 0 ? "bg-emerald-400" : "bg-rose-400"}`}
                style={{ width: `${Math.min(100, Math.abs(ticker.sentiment_score) * 100 || 8)}%` }}
              />
            </div>
            <p className="mt-2 text-sm capitalize text-slate-300">
              {ticker.sentiment_label} ({ticker.sentiment_score.toFixed(2)})
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}
