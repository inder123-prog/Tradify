from app.core.config import Settings


class ArticleSummarizer:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def summarize(self, title: str, body: str) -> str:
        text = f"{title}\n\n{body}".strip()
        if not self.settings.mock_mode and self.settings.openai_api_key:
            try:
                from openai import AsyncOpenAI

                client = AsyncOpenAI(api_key=self.settings.openai_api_key)
                response = await client.chat.completions.create(
                    model=self.settings.openai_model,
                    temperature=0.2,
                    messages=[
                        {
                            "role": "system",
                            "content": "Summarize financial news for investors in 2 concise sentences. Avoid investment advice.",
                        },
                        {"role": "user", "content": text[:6000]},
                    ],
                )
                return response.choices[0].message.content.strip()
            except Exception:
                pass
        return self._fallback(text)

    @staticmethod
    def _fallback(text: str) -> str:
        clean = " ".join(text.split())
        if len(clean) <= 280:
            return clean
        return f"{clean[:277].rstrip()}..."
