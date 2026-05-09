import type { Article } from "@/lib/types";

const toneClasses: Record<string, string> = {
  bullish: "bg-emerald-400/10 text-emerald-200 ring-emerald-400/30",
  bearish: "bg-rose-400/10 text-rose-200 ring-rose-400/30",
  neutral: "bg-slate-400/10 text-slate-200 ring-slate-400/30",
};

export function NewsFeed({ articles }: { articles: Article[] }) {
  return (
    <section className="glass rounded-3xl p-6">
      <div className="mb-5 flex items-center justify-between">
        <div>
          <p className="text-sm uppercase tracking-[0.28em] text-slate-400">Realtime feed</p>
          <h2 className="text-2xl font-semibold">AI-enriched market news</h2>
        </div>
        <span className="rounded-full bg-sky-400/10 px-3 py-1 text-sm text-sky-200">{articles.length} articles</span>
      </div>
      <div className="space-y-4">
        {articles.map((article) => (
          <article key={article.id} className="rounded-2xl border border-slate-700/70 bg-slate-950/35 p-4">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
              <span>{article.source}</span>
              <span>•</span>
              <time>{new Date(article.published_at).toLocaleString()}</time>
              <span
                className={`ml-auto rounded-full px-2.5 py-1 ring-1 ${
                  toneClasses[article.sentiment_label] || toneClasses.neutral
                }`}
              >
                {article.sentiment_label} {article.sentiment_score.toFixed(2)}
              </span>
            </div>
            <a className="mt-3 block text-lg font-semibold text-white hover:text-sky-200" href={article.url} target="_blank">
              {article.title}
            </a>
            <p className="mt-2 text-sm leading-6 text-slate-300">{article.summary || article.description}</p>
            <div className="mt-4 flex flex-wrap gap-2">
              {article.tickers.map((ticker) => (
                <span key={ticker} className="rounded-full bg-sky-500/10 px-2.5 py-1 text-xs font-medium text-sky-200">
                  ${ticker}
                </span>
              ))}
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
