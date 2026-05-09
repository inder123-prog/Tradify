import { Activity, Newspaper, Sparkles, TrendingUp } from "lucide-react";

import { fetchNews, fetchSentiment, fetchTrending } from "@/lib/api";
import { AiPanel } from "@/components/AiPanel";
import { MetricCard } from "@/components/MetricCard";
import { NewsFeed } from "@/components/NewsFeed";
import { SearchPanel } from "@/components/SearchPanel";
import { SentimentCards } from "@/components/SentimentCards";
import { TrendingTickers } from "@/components/TrendingTickers";
import type { Sentiment } from "@/lib/types";

const WATCHLIST = ["NVDA", "AMD", "MSFT", "TSLA"];

export const dynamic = "force-dynamic";

export default async function DashboardPage() {
  const [news, trending, sentiments] = await Promise.all([
    fetchNews({ limit: 30 }).catch(() => ({ items: [], count: 0 })),
    fetchTrending().catch(() => []),
    Promise.all(WATCHLIST.map((ticker) => fetchSentiment(ticker).catch(() => null))).then(
      (rows) => rows.filter(Boolean) as Sentiment[],
    ),
  ]);

  const bullish = news.items.filter((article) => article.sentiment_label === "bullish").length;
  const bearish = news.items.filter((article) => article.sentiment_label === "bearish").length;

  return (
    <main className="mx-auto min-h-screen max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
      <header className="flex flex-col gap-6 py-8 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full border border-sky-300/20 bg-sky-400/10 px-3 py-1 text-sm text-sky-100">
            <Sparkles size={16} /> AI financial intelligence MVP
          </div>
          <h1 className="mt-5 max-w-4xl text-4xl font-bold tracking-tight text-white sm:text-6xl">
            Real-time market news, sentiment, and AI insights.
          </h1>
          <p className="mt-4 max-w-2xl text-lg text-slate-300">
            Ingest GNews and Alpha Vantage articles, enrich them with FinBERT and OpenAI, and query the archive using RAG.
          </p>
        </div>
        <div className="flex gap-3 text-sky-200">
          <Newspaper />
          <Activity />
          <TrendingUp />
        </div>
      </header>

      <section className="grid gap-4 md:grid-cols-3">
        <MetricCard label="Articles" value={String(news.count)} />
        <MetricCard label="Bullish" value={String(bullish)} tone="bullish" />
        <MetricCard label="Bearish" value={String(bearish)} tone="bearish" />
      </section>

      <div className="mt-6">
        <SentimentCards sentiments={sentiments} />
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[1.45fr_0.95fr]">
        <NewsFeed articles={news.items} />
        <div className="space-y-6">
          <TrendingTickers tickers={trending} />
          <AiPanel />
          <SearchPanel />
        </div>
      </div>
    </main>
  );
}
