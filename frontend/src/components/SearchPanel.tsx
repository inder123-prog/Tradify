"use client";

import { useState } from "react";
import { Search } from "lucide-react";

import { fetchNews } from "@/lib/api";
import type { Article } from "@/lib/types";

export function SearchPanel() {
  const [query, setQuery] = useState("AI chips");
  const [results, setResults] = useState<Article[]>([]);
  const [loading, setLoading] = useState(false);

  async function submit() {
    setLoading(true);
    try {
      const data = await fetchNews({ q: query, limit: 8 });
      setResults(data.items);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="glass rounded-3xl p-6">
      <p className="text-sm uppercase tracking-[0.28em] text-slate-400">Semantic search</p>
      <h2 className="mt-1 text-2xl font-semibold">Find market narratives</h2>
      <form
        className="mt-5 flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          className="min-w-0 flex-1 rounded-2xl border border-slate-700 bg-slate-950/70 px-4 py-3 outline-none focus:border-sky-300"
        />
        <button className="rounded-2xl bg-white px-4 py-3 text-slate-950" disabled={loading}>
          <Search size={18} />
        </button>
      </form>
      <div className="mt-4 space-y-2">
        {results.map((article) => (
          <a key={article.id} href={article.url} target="_blank" className="block rounded-xl bg-slate-950/35 p-3 text-sm hover:bg-slate-900">
            <p className="font-medium text-white">{article.title}</p>
            <p className="mt-1 text-slate-400">{article.summary}</p>
          </a>
        ))}
      </div>
    </section>
  );
}
