from datetime import UTC, datetime, timedelta


def mock_articles() -> list[dict]:
    now = datetime.now(UTC)
    return [
        {
            "title": "Nvidia rallies as AI chip demand beats expectations",
            "url": "https://example.com/news/nvidia-ai-demand",
            "source": "MockWire",
            "author": "Market Desk",
            "published_at": now - timedelta(minutes=20),
            "description": "Nvidia shares rose after analysts highlighted record AI accelerator demand.",
            "content": "Nvidia rallied as cloud customers expanded AI infrastructure orders. Analysts raised revenue targets and cited strong demand for GPUs.",
            "image_url": None,
            "raw_payload": {"mock": True},
        },
        {
            "title": "AMD rises on new semiconductor product cycle",
            "url": "https://example.com/news/amd-product-cycle",
            "source": "MockWire",
            "author": "Semiconductor Bureau",
            "published_at": now - timedelta(hours=1),
            "description": "Advanced Micro Devices gained as investors priced in server CPU and AI accelerator growth.",
            "content": "AMD shares advanced after channel checks suggested stronger demand. The company is expected to benefit from a broad AI upgrade cycle.",
            "image_url": None,
            "raw_payload": {"mock": True},
        },
        {
            "title": "Intel slips after margin warning and foundry delays",
            "url": "https://example.com/news/intel-margin-warning",
            "source": "MockWire",
            "author": "Market Desk",
            "published_at": now - timedelta(hours=2),
            "description": "Intel traded lower after management warned about near-term margin pressure.",
            "content": "Intel declined after a weak margin outlook and delays in its foundry roadmap raised concerns about competitive positioning.",
            "image_url": None,
            "raw_payload": {"mock": True},
        },
        {
            "title": "Microsoft and OpenAI expand cloud AI partnership",
            "url": "https://example.com/news/microsoft-openai-cloud",
            "source": "MockWire",
            "author": "Cloud Desk",
            "published_at": now - timedelta(hours=4),
            "description": "Microsoft announced new AI infrastructure offerings for enterprise customers.",
            "content": "Microsoft expanded Azure AI services and highlighted strong enterprise demand. Investors viewed the update as supportive for cloud growth.",
            "image_url": None,
            "raw_payload": {"mock": True},
        },
        {
            "title": "Tesla faces downgrade as delivery risk grows",
            "url": "https://example.com/news/tesla-delivery-risk",
            "source": "MockWire",
            "author": "Autos Desk",
            "published_at": now - timedelta(hours=6),
            "description": "Tesla shares weakened after an analyst downgrade tied to delivery uncertainty.",
            "content": "Tesla fell after analysts cut estimates, citing weak demand signals, pricing pressure, and higher execution risk.",
            "image_url": None,
            "raw_payload": {"mock": True},
        },
    ]
