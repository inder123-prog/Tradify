"use client";

import { useState } from "react";
import { Bot, Send } from "lucide-react";

import { askAi } from "@/lib/api";
import type { AskAiResponse } from "@/lib/types";

const suggestions = ["Why is AMD rising?", "Summarize Nvidia news", "Show bearish semiconductor stocks"];

export function AiPanel() {
  const [question, setQuestion] = useState(suggestions[0]);
  const [response, setResponse] = useState<AskAiResponse | null>(null);
  const [loading, setLoading] = useState(false);

  async function submit(nextQuestion = question) {
    setLoading(true);
    setQuestion(nextQuestion);
    try {
      setResponse(await askAi(nextQuestion));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="glass rounded-3xl p-6">
      <div className="flex items-center gap-3">
        <div className="rounded-2xl bg-sky-400/10 p-3 text-sky-200">
          <Bot size={24} />
        </div>
        <div>
          <p className="text-sm uppercase tracking-[0.28em] text-slate-400">RAG assistant</p>
          <h2 className="text-2xl font-semibold">Ask AI about market moves</h2>
        </div>
      </div>
      <div className="mt-5 flex flex-wrap gap-2">
        {suggestions.map((item) => (
          <button
            key={item}
            onClick={() => submit(item)}
            className="rounded-full bg-slate-900 px-3 py-2 text-sm text-slate-200 hover:bg-sky-500/20"
          >
            {item}
          </button>
        ))}
      </div>
      <form
        className="mt-5 flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <input
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          className="min-w-0 flex-1 rounded-2xl border border-slate-700 bg-slate-950/70 px-4 py-3 outline-none focus:border-sky-300"
          placeholder="Ask about a ticker, sector, or sentiment..."
        />
        <button className="rounded-2xl bg-sky-400 px-4 py-3 font-semibold text-slate-950" disabled={loading}>
          <Send size={18} />
        </button>
      </form>
      <div className="mt-5 rounded-2xl bg-slate-950/35 p-4 text-sm leading-6 text-slate-200">
        {loading ? "Thinking over retrieved articles..." : response?.answer || "Ask a question to retrieve relevant articles and generate an answer."}
      </div>
      {response?.citations?.length ? (
        <div className="mt-4 space-y-2 text-sm">
          {response.citations.map((citation) => (
            <a key={citation.article_id} href={citation.url} target="_blank" className="block rounded-xl bg-slate-900/70 p-3 hover:bg-slate-800">
              <span className="text-sky-200">{citation.source}</span> - {citation.title}
            </a>
          ))}
        </div>
      ) : null}
    </section>
  );
}
