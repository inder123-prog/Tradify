# API integration examples

Set a base URL:

```bash
export API_BASE=http://localhost:8000
```

## Fetch latest news

```bash
curl "$API_BASE/news?limit=10"
```

Example response:

```json
{
  "items": [
    {
      "id": "article-id",
      "title": "Nvidia rallies as AI chip demand beats expectations",
      "url": "https://example.com/news/nvidia-ai-demand",
      "source": "MockWire",
      "published_at": "2026-05-09T08:00:00Z",
      "summary": "Nvidia rallied as cloud customers expanded AI infrastructure orders...",
      "sentiment_label": "bullish",
      "sentiment_score": 1.0,
      "tickers": ["NVDA"],
      "companies": ["NVIDIA"]
    }
  ],
  "count": 1
}
```

## Filter news by ticker

```bash
curl "$API_BASE/ticker/AMD?limit=5"
```

## Aggregate sentiment

```bash
curl "$API_BASE/sentiment/NVDA"
```

```json
{
  "symbol": "NVDA",
  "sentiment_label": "bullish",
  "sentiment_score": 0.82,
  "article_count": 4,
  "bullish_count": 3,
  "bearish_count": 0,
  "neutral_count": 1
}
```

## Trending tickers

```bash
curl "$API_BASE/trending?limit=10"
```

## Ask the AI assistant

```bash
curl -X POST "$API_BASE/ask-ai" \
  -H "Content-Type: application/json" \
  -d '{"question":"Why is AMD rising?","limit":6}'
```

```json
{
  "answer": "Based on the retrieved news, AMD sentiment is positive because...",
  "citations": [
    {
      "article_id": "article-id",
      "title": "AMD rises on new semiconductor product cycle",
      "source": "MockWire",
      "url": "https://example.com/news/amd-product-cycle",
      "published_at": "2026-05-09T07:00:00Z"
    }
  ]
}
```

## Trigger ingestion manually

```bash
curl -X POST "$API_BASE/ingest/run"
```

```json
{
  "fetched": 5,
  "inserted": 5,
  "updated": 0,
  "skipped": 0,
  "mode": "mock"
}
```

## JavaScript example

```ts
async function askMarketQuestion(question: string) {
  const response = await fetch("http://localhost:8000/ask-ai", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({question, limit: 6}),
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
```
